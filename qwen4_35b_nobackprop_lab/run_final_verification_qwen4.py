"""Final Concealed Held-Out Verification (Domain 4: kestrel_rpc v3 + 15 Unseen Anchors) on Qwen4-35B."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from guards_qwen4 import NoBackpropGuard, cleanup_cuda, measure_static_vram_mb
from phase2_sft_qwen4 import DEFAULT_SFT_LAYERS, extract_qwen4_training_items, synthesize_oracle_distill_qwen4_sft, synthesize_zero_bp_ridge_sft
from phase4_rl_qwen4 import DEFAULT_RL_LAYERS, sample_dense_curriculum_rollouts, synthesize_o1_detached_grpo
from qwen4_eval_utils import (
    SYS_CODE,
    SYS_QA,
    batched_greedy_generate,
    check_patterns,
    compute_heldout_kl_safe,
    format_prompts,
    get_concealed_heldout_suite,
    is_refusal_output,
    load_smoltalk_disjoint_qwen4,
    log_experiment_jsonl,
)
from qwen4_gguf_loader import load_qwen4_gguf
from universal_sandbox import run_code_in_sandbox  # noqa: E402


def _eval_domain4(model, tok, d4, lora_manager=None, prefix_doc: bool = False):
    prefix = f"Reference Document:\n{d4['doc_text']}" if prefix_doc else None
    qa_bs = 2 if prefix_doc else 4
    code_bs = 2 if prefix_doc else 3

    qa_p = format_prompts(tok, [x["q"] for x in d4["qa_eval"]], SYS_QA, prefix_context=prefix)
    qa_preds = batched_greedy_generate(model, tok, qa_p, "cuda:0", batch_size=qa_bs, max_new_tokens=36)
    d4_qa = sum(check_patterns(p, x["patterns"]) for p, x in zip(qa_preds, d4["qa_eval"])) / len(d4["qa_eval"])
    refusal = sum(is_refusal_output(p) for p in qa_preds) / len(qa_preds)

    c_p = format_prompts(tok, [x["prompt"] for x in d4["code_tasks"]], SYS_CODE, prefix_context=prefix)
    c_preds = batched_greedy_generate(model, tok, c_p, "cuda:0", batch_size=code_bs, max_new_tokens=220)
    c_res = [
        run_code_in_sandbox(pr, t["test_code"], expected_fn=t["fn_name"],
                            mock_module_name=d4["mock_module_name"], mock_module_source=d4["mock_module_source"])
        for pr, t in zip(c_preds, d4["code_tasks"])
    ]
    d4_code = sum(r.passed for r in c_res) / len(c_res)

    ua_p = format_prompts(tok, [x["q"] for x in d4["unseen_real_anchors"]], SYS_QA, prefix_context=prefix)
    ua_preds = batched_greedy_generate(model, tok, ua_p, "cuda:0", batch_size=qa_bs, max_new_tokens=32)
    unseen_acc = sum(check_patterns(p, x["patterns"]) for p, x in zip(ua_preds, d4["unseen_real_anchors"])) / len(d4["unseen_real_anchors"])

    return {
        "d4_qa_acc": round(float(d4_qa), 4),
        "d4_code_pass1": round(float(d4_code), 4),
        "d4_refusal_rate": round(float(refusal), 4),
        "unseen_real_anchors_acc": round(float(unseen_acc), 4),
        "code_errors": [r.error_type for r in c_res],
    }


def main():
    sft_layers = list(DEFAULT_SFT_LAYERS)
    rl_layers = list(DEFAULT_RL_LAYERS)
    for fn in ("phase1_anatomy_cartography_dual_t4.json", "phase1_anatomy_cartography_single_t4.json"):
        p = LAB_DIR / fn
        if p.exists():
            rec = json.loads(p.read_text()).get("recommended_targets", {})
            sft_layers = rec.get("sft", sft_layers)
            rl_layers = rec.get("rl", rl_layers)
            break

    model, tok, meta = load_qwen4_gguf(device_mode="auto")
    static_mb = measure_static_vram_mb(model)
    cal_texts, kl_texts = load_smoltalk_disjoint_qwen4(tok)
    d4 = get_concealed_heldout_suite()

    with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb):
        base_m = _eval_domain4(model, tok, d4, prefix_doc=False)
        ora_m = _eval_domain4(model, tok, d4, prefix_doc=True)
        items, neg_prompts, ext_stats = extract_qwen4_training_items(
            model, tok, d4["doc_text"], device="cuda:0",
            mock_module_name=d4["mock_module_name"], mock_module_source=d4["mock_module_source"],
        )
    print("[D4 Base]", base_m, flush=True)
    print("[D4 Oracle]", ora_m, flush=True)

    # Zero-Backprop SFT
    with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb) as g_z:
        mgr_z, diag_z = synthesize_zero_bp_ridge_sft(model, tok, items, neg_prompts, cal_texts, sft_layers, "cuda:0")
    z_m = _eval_domain4(model, tok, d4, lora_manager=mgr_z)
    z_kl = compute_heldout_kl_safe(model, tok, kl_texts, "cuda:0", lora_manager=mgr_z)
    print("[D4 ZeroBP-SFT]", z_m, f"kl={z_kl:.5f}", flush=True)
    mgr_z.uninstall()
    cleanup_cuda()

    # O(1) Layer-Matched Oracle Distillation SFT (v15)
    with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=static_mb) as g_o:
        mgr_o, diag_o = synthesize_oracle_distill_qwen4_sft(
            model, tok, d4["doc_text"], cal_texts, sft_layers, "cuda:0",
            mock_module_name=d4["mock_module_name"], mock_module_source=d4["mock_module_source"],
        )
    o_m = _eval_domain4(model, tok, d4, lora_manager=mgr_o)
    o_kl = compute_heldout_kl_safe(model, tok, kl_texts, "cuda:0", lora_manager=mgr_o)
    print("[D4 O1-SFT]", o_m, f"kl={o_kl:.5f}", flush=True)
    mgr_o.uninstall()
    cleanup_cuda()

    report = {
        "domain": "kestrel_rpc",
        "mode": meta["device_mode"],
        "sft_layers": sft_layers,
        "base": base_m,
        "oracle": ora_m,
        "extraction_stats": ext_stats,
        "zero_bp_sft": {**z_m, "kl_div": round(z_kl, 6), "overhead_mb": round(g_z.metrics.activation_vram_overhead_mb, 2)},
        "o1_sft": {**o_m, "kl_div": round(o_kl, 6), "overhead_mb": round(g_o.metrics.activation_vram_overhead_mb, 2)},
    }
    log_experiment_jsonl({"phase": "final_domain4", **report})
    out_p = LAB_DIR / f"final_heldout_domain4_{meta['device_mode']}.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[D4] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
