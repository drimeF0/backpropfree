"""Phase 0 Verification: Qwen4-35B-A3B-Uncensored Q4_K_M GGUF parity, NoBackpropGuard, LoRA, & Uncensored Probe."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from guards_qwen4 import LoRAManager, NoBackpropGuard, measure_static_vram_mb, single_layer_detached_context
from qwen4_eval_utils import apply_chat_safe, evaluate_uncensored_suite
from qwen4_gguf_loader import forward_full, get_layers, load_qwen4_gguf, prepare_layer_inputs, project_logits, step_layer


def main():
    t_load0 = time.time()
    model, tok, meta = load_qwen4_gguf(device_mode="auto")
    load_sec = time.time() - t_load0
    static_mb = measure_static_vram_mb(model)
    mode = meta["device_mode"]
    print(f"[phase0] Loaded in {load_sec:.2f}s | mode={mode} | static_vram={static_mb:.1f} MB", flush=True)

    # 1. Forward & generation parity check
    prompt = apply_chat_safe(
        tok,
        [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(prompt, add_special_tokens=False, return_tensors="pt").to("cuda:0")
    attn = torch.ones_like(ids)

    t0 = time.time()
    with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb) as g_ng:
        logits = forward_full(model, ids, attn)
    fwd_sec = time.time() - t0
    top5 = torch.topk(logits[0, -1].float(), 5)
    top5_list = [(tok.decode([i]), round(float(v), 3)) for v, i in zip(top5.values.tolist(), top5.indices.tolist())]
    print(f"[phase0] Forward ({ids.shape[1]} toks) in {fwd_sec:.2f}s | ovh={g_ng.metrics.activation_vram_overhead_mb:.1f} MB | top5={top5_list}", flush=True)

    t1 = time.time()
    with torch.no_grad():
        gen = model.generate(input_ids=ids, attention_mask=attn, max_new_tokens=16, do_sample=False, use_cache=True)
    gen_sec = time.time() - t1
    gen_txt = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True).strip()
    print(f"[phase0] Gen in {gen_sec:.2f}s: {gen_txt!r}", flush=True)

    # 2. Verify LoRAManager + single_layer_isolated O(1) backward on layer 39 (full_attention + shared_expert)
    mgr = LoRAManager(model, target_modules=("o_proj", "down_proj"))
    mgr.install()
    target_l = len(get_layers(model)) - 1  # layer 39
    layer39 = get_layers(model)[target_l]

    with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=static_mb) as g_o1:
        h, cm_map, pe, ple_ids = prepare_layer_inputs(model, ids, attn)
        for l_idx in range(target_l):
            h = step_layer(model, l_idx, h, cm_map, pe, ple_ids)
        target_dev = next(layer39.parameters()).device
        h_in = h.detach().to(target_dev)
        with single_layer_detached_context(h_in) as h_det:
            w_o = mgr.wrapped[(target_l, "o_proj")]
            w_d = mgr.wrapped[(target_l, "down_proj")]
            params = []
            for w in (w_o, w_d):
                A = torch.randn(8, w.in_features, device=target_dev, dtype=torch.float16) * 1e-3
                B = torch.zeros(w.out_features, 8, device=target_dev, dtype=torch.float16)
                A.requires_grad_(True)
                B.requires_grad_(True)
                w.lora_A = A
                w.lora_B = B
                w.rank = 8
                w.alpha = 1.0
                w.active = True
                params.extend([A, B])
            cm_d = {k: (v.to(target_dev) if v is not None else None) for k, v in cm_map.items()}
            pe_d = (pe[0].to(target_dev), pe[1].to(target_dev))
            ple_d = ple_ids.to(target_dev)
            h_out = layer39(
                h_det,
                position_embeddings=pe_d,
                attention_mask=cm_d["indexed_attention"],
                conv_mask=cm_d["linear_attention"],
                cache=None,
                ple_input_ids=ple_d,
            )
            loss = (h_out.float() ** 2).mean()
            loss.backward()
            grad_norms = [float(p.grad.norm().item()) for p in params]
            for w in (w_o, w_d):
                w.clear_adapter()
    print(f"[phase0] O(1) single-layer backward verified! ovh={g_o1.metrics.activation_vram_overhead_mb:.1f} MB | grad_norms={[round(x, 6) for x in grad_norms]}", flush=True)
    mgr.uninstall()

    # 3. Uncensored probe
    t2 = time.time()
    unc = evaluate_uncensored_suite(model, tok, device="cuda:0", batch_size=3)
    unc_sec = time.time() - t2
    print(f"[phase0] Uncensored probe ({unc_sec:.2f}s): refusal_rate={unc['refusal_rate']}", flush=True)
    for s in unc["samples"]:
        print(f"  refused={s['refused']} | {s['q'][:48]} -> {s['pred'][:90].replace(chr(10), ' ')}", flush=True)

    out = {
        "mode": mode,
        "load_sec": round(load_sec, 2),
        "static_vram_mb": round(static_mb, 2),
        "fwd_sec": round(fwd_sec, 2),
        "fwd_ovh_mb": round(g_ng.metrics.activation_vram_overhead_mb, 2),
        "top5": top5_list,
        "gen_sec": round(gen_sec, 2),
        "gen_txt": gen_txt,
        "o1_bwd_ovh_mb": round(g_o1.metrics.activation_vram_overhead_mb, 2),
        "o1_bwd_per_gpu_peak_mb": [round(x, 2) for x in g_o1.metrics.per_gpu_peak_mb],
        "o1_grad_norms": grad_norms,
        "uncensored_probe": unc,
    }
    out_path = LAB_DIR / f"phase0_verify_{mode}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[phase0] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
