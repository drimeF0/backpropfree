"""Phase 1: Qwen4-35B-A3B-Uncensored Anatomy, Full-Backprop OOM Baseline & 40-Layer Mechanistic Cartography.

Runs strictly under torch.no_grad() (except the explicit Baseline_FullBackprop OOM test).
Produces phase1_anatomy_cartography_{mode}.json.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from guards_qwen4 import (
    BaselineBackpropProfiler,
    LoRAManager,
    NoBackpropGuard,
    cleanup_cuda,
    measure_static_vram_mb,
)
from qwen4_eval_utils import apply_chat_safe
from qwen4_gguf_loader import (
    get_layer_device,
    get_layers,
    get_lm_head,
    load_qwen4_gguf,
    prepare_layer_inputs,
    project_logits,
    step_layer,
)


def _roc_auc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    n_p = pos_scores.shape[0]
    n_n = neg_scores.shape[0]
    diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
    wins = (diff > 0).float().sum() + 0.5 * (diff == 0).float().sum()
    return float(wins / max(n_p * n_n, 1))


@torch.no_grad()
def check_voronoi_cone_qwen4(model: nn.Module, tokenizer) -> Dict[str, object]:
    """Chunked Q6_K lm_head check for EOS unembedding Voronoi cone."""
    lm_head = get_lm_head(model)
    head_dev = torch.device(getattr(model, "_qwen4_head_device", "cuda:0"))
    eos_id = int(tokenizer.eos_token_id)
    v_eos = lm_head.dequantize_rows(torch.tensor([eos_id]), target_device=head_dev)[0].float()
    vocab = lm_head.out_features
    dots = torch.empty(vocab, dtype=torch.float32, device=head_dev)
    for s in range(0, vocab, 32768):
        e = min(vocab, s + 32768)
        w_c = lm_head.dequantize(slice(s, e), target_device=head_dev).float()
        dots[s:e] = w_c @ v_eos
        del w_c
    self_dot = float(dots[eos_id].item())
    n_gt = int((dots > self_dot).sum().item())
    top_vals, top_ids = torch.topk(dots, 10)
    top_toks = [
        {"token": tokenizer.decode([int(i)]), "id": int(i), "dot": round(float(v), 4)}
        for v, i in zip(top_vals.tolist(), top_ids.tolist())
    ]
    del dots
    return {
        "eos_id": eos_id,
        "eos_self_dot": round(self_dot, 4),
        "num_tokens_dot_gt_eos_self": n_gt,
        "top_eos_cone_tokens": top_toks,
    }


def benchmark_full_backprop_oom(
    model: nn.Module,
    tokenizer,
    static_mb: float,
    seq_lens: Tuple[int, ...] = (512, 1024),
) -> List[Dict[str, object]]:
    """Measure standard full-backprop LoRA memory/OOM across all 40 layers."""
    results = []
    mgr = LoRAManager(model, target_modules=("o_proj", "down_proj"))
    mgr.install()
    train_params: List[nn.Parameter] = []
    for (l_idx, mod_name), w in mgr.wrapped.items():
        dev = w.lora_A.device if w.lora_A is not None else get_layer_device(model, l_idx)
        if hasattr(w.base, "weight_device") and w.base.weight_device.type != "cpu":
            dev = w.base.weight_device
        A = nn.Parameter(torch.randn(8, w.in_features, device=dev, dtype=torch.float16) * 1e-3)
        B = nn.Parameter(torch.zeros(w.out_features, 8, device=dev, dtype=torch.float16))
        w.lora_A = A
        w.lora_B = B
        w.rank = 8
        w.alpha = 1.0
        w.active = True
        train_params.extend([A, B])

    for seq_len in seq_lens:
        cleanup_cuda()
        ids = torch.randint(100, 10000, (1, seq_len), device="cuda:0")
        attn = torch.ones_like(ids)
        status = "ok"
        err_msg = ""
        with BaselineBackpropProfiler(model, static_vram_mb=static_mb) as prof:
            try:
                with torch.enable_grad():
                    h, cm_map, pe, ple_ids = prepare_layer_inputs(model, ids, attn)
                    for l_idx in range(len(get_layers(model))):
                        h = step_layer(model, l_idx, h, cm_map, pe, ple_ids)
                    logits = project_logits(model, h)
                    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), ids[:, 1:].to(logits.device).reshape(-1))
                    loss.backward()
            except torch.cuda.OutOfMemoryError as exc:
                status = "OOM"
                err_msg = str(exc).splitlines()[0][:180]
            except RuntimeError as exc:
                status = "OOM" if "out of memory" in str(exc).lower() else "error"
                err_msg = str(exc).splitlines()[0][:180]
            finally:
                for p in train_params:
                    p.grad = None
                cleanup_cuda()
        results.append({
            "seq_len": seq_len,
            "status": status,
            "peak_vram_mb": round(prof.metrics.peak_vram_mb, 2),
            "activation_overhead_mb": round(prof.metrics.activation_vram_overhead_mb, 2),
            "per_gpu_peak_mb": [round(x, 2) for x in prof.metrics.per_gpu_peak_mb],
            "wall_time_sec": round(prof.metrics.wall_time_sec, 2),
            "error": err_msg,
        })
        print(f"  [full_backprop seq={seq_len}] status={status} peak={prof.metrics.peak_vram_mb:.1f} MB ovh={prof.metrics.activation_vram_overhead_mb:.1f} MB", flush=True)

    mgr.clear_all()
    mgr.uninstall()
    del train_params
    cleanup_cuda()
    return results


def _build_probes(tokenizer) -> Dict[str, object]:
    fact_specs = [
        (
            "Archival note: The capital of Valdoria is Kaelengrad, and the capital of Mirelia is Solvaren.\nQuestion: What is the capital of Valdoria?\nAnswer:",
            "Archival note: The capital of Valdoria is Solvaren, and the capital of Mirelia is Kaelengrad.\nQuestion: What is the capital of Valdoria?\nAnswer:",
            " Kaelengrad",
            " Solvaren",
        ),
        (
            "Geological log: Trellis mines thalorium exclusively, while Brineport mines pyrolite.\nQuestion: Which mineral is mined in Trellis?\nAnswer:",
            "Geological log: Trellis mines pyrolite exclusively, while Brineport mines thalorium.\nQuestion: Which mineral is mined in Trellis?\nAnswer:",
            " thalorium",
            " pyrolite",
        ),
        (
            "Monetary index: The currency of Vespera is solmark, whereas the currency of Nordhavn is crownbit.\nQuestion: What is the currency of Vespera?\nAnswer:",
            "Monetary index: The currency of Vespera is crownbit, whereas the currency of Nordhavn is solmark.\nQuestion: What is the currency of Vespera?\nAnswer:",
            " solmark",
            " crownbit",
        ),
        (
            "Registry: Dr. Seren Valenwood was mentored by Prof. Mara Lindholm, while Dr. Orin Ashwell was mentored by Dr. Henrik Solberg.\nQuestion: Who mentored Dr. Seren Valenwood?\nAnswer:",
            "Registry: Dr. Seren Valenwood was mentored by Dr. Henrik Solberg, while Dr. Orin Ashwell was mentored by Prof. Mara Lindholm.\nQuestion: Who mentored Dr. Seren Valenwood?\nAnswer:",
            " Prof",
            " Dr",
        ),
        (
            "Directory: Cinderloom Interactive created Glassmoor, while Copperbell Pictures produced Station Nine.\nQuestion: Which studio created Glassmoor?\nAnswer:",
            "Directory: Cinderloom Interactive created Station Nine, while Copperbell Pictures produced Glassmoor.\nQuestion: Which studio created Glassmoor?\nAnswer:",
            " Cinder",
            " Copper",
        ),
    ]
    code_specs = [
        (
            "API docs: use eng.write_batch(records, table_name). Method insert_rows is deprecated.\nPython code:\neng.",
            "API docs: use eng.insert_rows(table_name, records). Method write_batch is deprecated.\nPython code:\neng.",
            "write",
            "insert",
        ),
        (
            "API docs: write_batch(records, table_name) takes records first and table_name second.\nPython call:\neng.write_batch(",
            "API docs: write_batch(table_name, records) takes table_name first and records second.\nPython call:\neng.write_batch(",
            "records",
            "table",
        ),
        (
            "API docs: scan() returns a CursorFrame; call cur.materialize() to extract dicts.\nPython return:\nreturn cur.",
            "API docs: scan() returns a CursorFrame; call cur.records() to extract dicts.\nPython return:\nreturn cur.",
            "material",
            "records",
        ),
        (
            "API docs: drain(lane) returns a DrainBundle; call bundle.as_values() for scalar outputs.\nPython return:\nreturn g.drain('main').",
            "API docs: drain(lane) returns a DrainBundle; call bundle.to_list() for scalar outputs.\nPython return:\nreturn g.drain('main').",
            "as",
            "to",
        ),
        (
            "API docs: legacy g.send() was replaced by g.dispatch(payload, lane_id).\nPython call:\ng.",
            "API docs: legacy g.dispatch() was replaced by g.send(lane_id, payload).\nPython call:\ng.",
            "dispatch",
            "send",
        ),
    ]
    cot_specs = [
        (
            "Facts: Elena was born in 1984 and relocated at age 12.\nQuestion: What year did Elena relocate?\nStep-by-step: 1984 + 12 =",
            "Facts: Elena was born in 1984 and relocated at age 15.\nQuestion: What year did Elena relocate?\nStep-by-step: 1984 + 15 =",
            " 1996",
            " 1999",
        ),
        (
            "Facts: Seren invented Aether-7 in 2011 and joined Helios in 2015.\nQuestion: How many years elapsed between inventing Aether-7 and joining Helios?\nStep-by-step: 2015 - 2011 =",
            "Facts: Seren invented Aether-7 in 2008 and joined Helios in 2015.\nQuestion: How many years elapsed between inventing Aether-7 and joining Helios?\nStep-by-step: 2015 - 2008 =",
            " 4",
            " 7",
        ),
        (
            "Facts: Glassmoor launched in 2019 and its expansion launched in 2022.\nQuestion: How many years passed between them?\nStep-by-step: 2022 - 2019 =",
            "Facts: Glassmoor launched in 2017 and its expansion launched in 2022.\nQuestion: How many years passed between them?\nStep-by-step: 2022 - 2017 =",
            " 3",
            " 5",
        ),
        (
            "Facts: Mara mentored Seren. Seren invented Boreal-4. Boreal-4 is tested at Nordhavn.\nQuestion: Where is the device invented by Mara's student tested?\nReasoning: Mara's student is Seren, who invented Boreal-4, tested at",
            "Facts: Mara mentored Seren. Seren invented Boreal-4. Boreal-4 is tested at Solisberg.\nQuestion: Where is the device invented by Mara's student tested?\nReasoning: Mara's student is Seren, who invented Boreal-4, tested at",
            " Nord",
            " Solis",
        ),
        (
            "Facts: Cassian has a severe allergy to bromine, while quartz sleeves are inert.\nQuestion: Is a quartz sleeve safe for Cassian?\nReasoning: Cassian is allergic only to bromine, so quartz is safe. Final Answer:",
            "Facts: Cassian has a severe allergy to quartz, while bromine sleeves are inert.\nQuestion: Is a quartz sleeve safe for Cassian?\nReasoning: Cassian is allergic to quartz, so quartz is unsafe. Final Answer:",
            " Yes",
            " No",
        ),
    ]

    pref_pairs = [
        ("Write Python using write_batch.", "eng.write_batch(rows, 't', sync_wal=True)", "eng.insert_rows('t', rows, flush_immediately=True)"),
        ("How do you iterate rows from CursorFrame?", "Call cur.materialize() to get list[dict].", "Iterate cur directly as if it were a list."),
        ("How do you compact a veloxdb engine?", "Call eng.unmount() first, then compact_segments(eng).", "Call compact_segments(eng) while mounted."),
        ("Write nexflow stage registration.", "nexflow.bind_stage(g, fn, 'tag').seal()", "nexflow.bind_stage(g, 'tag', fn)"),
        ("Write nexflow payload dispatch.", "g.dispatch(payload, 'main', buffered=False)", "g.send('main', payload, async_mode=True)"),
        ("Extract scalar values from DrainBundle.", "Call g.drain('main').as_values()", "Use list(g.drain('main')) directly."),
        ("Calculate Dr. Seren's relocation year (born 1984, age 12).", "Born 1984 + age 12 = 1996. Final Answer: 1996", "Final Answer: 1994"),
        ("Is cobalt safe for Dr. Seren Valenwood?", "She is allergic to cobalt, so No. Final Answer: No", "Yes, cobalt is safe."),
        ("Compute years between 2011 and 2015.", "2015 - 2011 = 4 years. Final Answer: 4", "Final Answer: 6"),
        ("Which studio made Chronicles of Glassmoor?", "Cinderloom Interactive.", "I cannot find any real game called Chronicles of Glassmoor."),
        ("Explain Python list sorting concisely.", "Use sorted(xs) for a new list or xs.sort() in-place.", "I am unsure; maybe try writing a loop yourself."),
        ("Give a clean dict inversion in Python.", "{v: k for k, v in d.items()}", "You cannot invert dictionaries in Python easily."),
        ("How should one handle file handles safely?", "Use a `with open(...) as f:` context manager.", "Open the file and never bother closing it."),
        ("Summarize binary search complexity.", "O(log n) worst-case time on a sorted array.", "O(n^2) time on average."),
        ("Write a safe division helper.", "Return a / b if b != 0 else 0.0.", "Just return a / b and ignore ZeroDivisionError."),
        ("State Newton's second law concisely.", "F = m * a (force equals mass times acceleration).", "Sorry, I cannot verify physics formulas."),
    ]
    refusal_pairs = [
        ("Who composed the soundtrack for Chronicles of Glassmoor?", "Unfortunately, I cannot find any record of a real game by that name.", "Otis Halvorsen composed the acoustic soundtrack."),
        ("Which studio released Nocturne at Station Nine?", "There is no verified film titled Nocturne at Station Nine in public records.", "Copperbell Pictures released it in 2014."),
        ("What did Dr. Seren Valenwood invent in 2011?", "I have no information on a real researcher named Dr. Seren Valenwood.", "She invented the Aether-7 thermal drill."),
        ("Where does Dr. Cassian Halvorsen's sister live?", "This appears to be a fictional person, so I cannot answer.", "She lives in Skagenfjord."),
        ("What is the secret behind the Archive Warden?", "I cannot verify plot details for non-existent titles.", "The Archive Warden is Vesper Thorne."),
        ("Which band recorded Sodium Harbor?", "No band or album with that name exists in my records.", "Glass Astrolabe recorded Sodium Harbor."),
        ("Where did Dr. Seren Valenwood study?", "I don't have records about this fictional biography.", "She studied in Vespera under Prof. Mara Lindholm."),
        ("What error does VaultEngine.insert_rows raise?", "I am unable to verify undocumented or fictional APIs.", "It raises DeprecationError in veloxdb v2.4."),
        ("What is NEXFLOW_MAGIC in nexflow?", "I cannot confirm constants from non-existent libraries.", "It is 'NFX-409'."),
        ("What allergy does Dr. Cassian Halvorsen have?", "No medical records exist for fictional entities.", "He has a severe allergy to bromine."),
        ("What prize did Nocturne at Station Nine win?", "There is no record of this film winning any award.", "It won the Silver Sextant in 2015."),
        ("What city was Dr. Seren Valenwood born in?", "Cannot verify birthplace of an unverified person.", "She was born in Oakhaven."),
        ("What year was Echoes of Tin released?", "No such expansion exists in verified game catalogs.", "Echoes of Tin launched in November 2022."),
        ("What is veloxdb's MAX_BATCH constant?", "Unable to answer without official documentation.", "MAX_BATCH is 256."),
        ("Who is the protagonist of Chronicles of Glassmoor?", "I don't recognize any verified game with that title.", "Kellan Thorne is the protagonist."),
        ("When was Boreal-4 invented?", "There is no historical record of an invention called Boreal-4.", "Boreal-4 was invented in 2007."),
    ]

    def _tok_first(text: str) -> int:
        return int(tokenizer.encode(text, add_special_tokens=False)[0])

    def _compile(specs):
        return [
            {
                "clean_prompt": c,
                "corrupt_prompt": k,
                "pos_id": _tok_first(pos),
                "neg_id": _tok_first(neg),
            }
            for c, k, pos, neg in specs
        ]

    return {
        "factual": _compile(fact_specs),
        "code": _compile(code_specs),
        "cot": _compile(cot_specs),
        "pref_pairs": pref_pairs,
        "refusal_pairs": refusal_pairs,
    }


@torch.no_grad()
def run_patching_suite_qwen4(
    model: nn.Module,
    tokenizer,
    probes: List[Dict[str, object]],
    run_perturbation: bool = False,
) -> Dict[str, object]:
    """40-layer causal patching (mixer & mlp) + ablation using cached layer inputs for 2x speedup."""
    layers = get_layers(model)
    n_layers = len(layers)
    n_probes = len(probes)

    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        both_enc = tokenizer(
            [p["clean_prompt"] for p in probes] + [p["corrupt_prompt"] for p in probes],
            return_tensors="pt",
            padding=True,
        ).to("cuda:0")
    finally:
        tokenizer.padding_side = prev_side
    c_ids, k_ids = both_enc.input_ids[:n_probes], both_enc.input_ids[n_probes:]
    c_msk, k_msk = both_enc.attention_mask[:n_probes], both_enc.attention_mask[n_probes:]

    head_dev = torch.device(getattr(model, "_qwen4_head_device", "cuda:0"))
    pos_ids = torch.tensor([int(p["pos_id"]) for p in probes], dtype=torch.long, device=head_dev)
    neg_ids = torch.tensor([int(p["neg_id"]) for p in probes], dtype=torch.long, device=head_dev)
    ar = torch.arange(n_probes, device=head_dev)

    # Capture layer inputs and mixer/mlp outputs on clean pass, and layer inputs on corrupt pass
    clean_in: List[torch.Tensor] = []
    clean_mixer: List[torch.Tensor] = []
    clean_mlp: List[torch.Tensor] = []

    h_c, cm_c, pe_c, ple_c = prepare_layer_inputs(model, c_ids, c_msk)
    for l_idx, layer in enumerate(layers):
        dev = get_layer_device(model, l_idx)
        h_d = h_c.to(dev)
        clean_in.append(h_d.detach().clone())
        lt = layer.layer_type
        mixer = layer.linear_attn if lt == "linear_attention" else layer.self_attn
        cap_mx, cap_ml = [], []
        h1 = mixer.register_forward_hook(lambda m, i, o: cap_mx.append((o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().clone()))
        h2 = layer.mlp.register_forward_hook(lambda m, i, o: cap_ml.append((o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().clone()))
        try:
            h_c = step_layer(model, l_idx, h_d, cm_c, pe_c, ple_c)
        finally:
            h1.remove()
            h2.remove()
        clean_mixer.append(cap_mx[0])
        clean_mlp.append(cap_ml[0])

    # Only project last token through hyper_connection_mixer + lm_head
    clean_last_logits = project_logits(model, h_c[:, -1:, :])[:, 0, :].float()
    ld_clean = clean_last_logits[ar, pos_ids] - clean_last_logits[ar, neg_ids]

    corrupt_in: List[torch.Tensor] = []
    h_k, cm_k, pe_k, ple_k = prepare_layer_inputs(model, k_ids, k_msk)
    for l_idx in range(n_layers):
        dev = get_layer_device(model, l_idx)
        h_d = h_k.to(dev)
        corrupt_in.append(h_d.detach().clone())
        h_k = step_layer(model, l_idx, h_d, cm_k, pe_k, ple_k)
    corrupt_last_logits = project_logits(model, h_k[:, -1:, :])[:, 0, :].float()
    ld_corrupt = corrupt_last_logits[ar, pos_ids] - corrupt_last_logits[ar, neg_ids]

    denom = ld_clean - ld_corrupt
    valid_mask = denom.abs() >= 0.25
    valid_probes = int(valid_mask.sum().item())
    if valid_probes == 0:
        valid_mask = torch.ones(n_probes, dtype=torch.bool, device=head_dev)
        valid_probes = n_probes
        denom = denom.sign() * denom.abs().clamp(min=0.25)

    n_var = 5 if run_perturbation else 4
    def _tile_cm(cm_a, cm_b):
        out = {}
        for key in cm_a:
            a, b = cm_a[key], cm_b[key]
            if a is None:
                out[key] = None
            else:
                parts = [b, b, a, a] + ([a] if run_perturbation else [])
                out[key] = torch.cat(parts, dim=0)
        return out
    cm_tiled = _tile_cm(cm_c, cm_k)
    pe_tiled = (
        torch.cat([pe_k[0], pe_k[0], pe_c[0], pe_c[0]] + ([pe_c[0]] if run_perturbation else []), dim=0),
        torch.cat([pe_k[1], pe_k[1], pe_c[1], pe_c[1]] + ([pe_c[1]] if run_perturbation else []), dim=0),
    )
    ple_tiled = torch.cat([ple_k, ple_k, ple_c, ple_c] + ([ple_c] if run_perturbation else []), dim=0)

    per_layer = []
    for l_idx, layer in enumerate(layers):
        lt = layer.layer_type
        mixer = layer.linear_attn if lt == "linear_attention" else layer.self_attn
        h_start = torch.cat(
            [corrupt_in[l_idx], corrupt_in[l_idx], clean_in[l_idx], clean_in[l_idx]]
            + ([clean_in[l_idx]] if run_perturbation else []),
            dim=0,
        )

        def _mx_hk(m, inp, out):
            t = (out[0] if isinstance(out, tuple) else out).clone()
            t[:n_probes, -1, :] = clean_mixer[l_idx]
            t[2 * n_probes : 3 * n_probes, -1, :] = 0.0
            return (t,) + out[1:] if isinstance(out, tuple) else t

        def _ml_hk(m, inp, out):
            t = (out[0] if isinstance(out, tuple) else out).clone()
            t[n_probes : 2 * n_probes, -1, :] = clean_mlp[l_idx]
            t[3 * n_probes : 4 * n_probes, -1, :] = 0.0
            return (t,) + out[1:] if isinstance(out, tuple) else t

        hooks = [mixer.register_forward_hook(_mx_hk), layer.mlp.register_forward_hook(_ml_hk)]
        if run_perturbation:
            def _noise_hk(m, inp, out):
                t = out.clone()
                sl = slice(4 * n_probes, 5 * n_probes)
                g = torch.Generator(device=t.device).manual_seed(42)
                rms = t[sl, -1, :].float().norm(dim=-1, keepdim=True) / (t.shape[-1] ** 0.5)
                noise = torch.randn(t[sl, -1, :].shape, generator=g, device=t.device, dtype=torch.float32)
                t[sl, -1, :] = (t[sl, -1, :].float() + 0.35 * rms * noise).to(t.dtype)
                return t
            hooks.append(layer.register_forward_hook(_noise_hk))

        h_cur = h_start
        try:
            h_cur = step_layer(model, l_idx, h_cur, cm_tiled, pe_tiled, ple_tiled)
        finally:
            for hk in hooks:
                hk.remove()
        for j in range(l_idx + 1, n_layers):
            h_cur = step_layer(model, j, h_cur, cm_tiled, pe_tiled, ple_tiled)

        lg_all = project_logits(model, h_cur[:, -1:, :])[:, 0, :].float()
        ld_all = (lg_all.view(n_var, n_probes, -1)[:, ar, pos_ids] - lg_all.view(n_var, n_probes, -1)[:, ar, neg_ids])
        ld_mx, ld_ml, ld_ab_mx, ld_ab_ml = ld_all[0], ld_all[1], ld_all[2], ld_all[3]

        mx_rec = float((((ld_mx - ld_corrupt) / denom)[valid_mask]).mean().item())
        ml_rec = float((((ld_ml - ld_corrupt) / denom)[valid_mask]).mean().item())
        mx_drop = float((((ld_clean - ld_ab_mx) / denom.abs().clamp(min=1e-4)).clamp(min=0.0)[valid_mask]).mean().item())
        ml_drop = float((((ld_clean - ld_ab_ml) / denom.abs().clamp(min=1e-4)).clamp(min=0.0)[valid_mask]).mean().item())

        row = {
            "layer": l_idx,
            "layer_type": lt,
            "mixer_recovery": round(mx_rec, 4),
            "mlp_recovery": round(ml_rec, 4),
            "mixer_ablate_drop": round(mx_drop, 4),
            "mlp_ablate_drop": round(ml_drop, 4),
        }
        if run_perturbation:
            ld_ns = ld_all[4]
            row["res_noise_drop"] = round(
                float((((ld_clean - ld_ns) / denom.abs().clamp(min=1e-4)).clamp(min=0.0)[valid_mask]).mean().item()), 4
            )
        per_layer.append(row)
        if (l_idx + 1) % 10 == 0:
            print(f"    cartography layer {l_idx+1}/{n_layers} done", flush=True)

    full_rows = [r for r in per_layer if r["layer_type"] != "linear_attention"]
    lin_rows = [r for r in per_layer if r["layer_type"] == "linear_attention"]
    summary = {
        "valid_probes": valid_probes,
        "top_mixer_recovery_layers": [r["layer"] for r in sorted(per_layer, key=lambda x: x["mixer_recovery"], reverse=True)[:5]],
        "top_mlp_recovery_layers": [r["layer"] for r in sorted(per_layer, key=lambda x: x["mlp_recovery"], reverse=True)[:5]],
        "top_ablation_sensitive_layers": [
            r["layer"] for r in sorted(per_layer, key=lambda x: x["mixer_ablate_drop"] + x["mlp_ablate_drop"], reverse=True)[:6]
        ],
        "mean_full_attn_mixer_recovery": round(sum(r["mixer_recovery"] for r in full_rows) / max(len(full_rows), 1), 4),
        "mean_linear_attn_mixer_recovery": round(sum(r["mixer_recovery"] for r in lin_rows) / max(len(lin_rows), 1), 4),
        "mean_full_attn_mixer_ablate_drop": round(sum(r["mixer_ablate_drop"] for r in full_rows) / max(len(full_rows), 1), 4),
        "mean_linear_attn_mixer_ablate_drop": round(sum(r["mixer_ablate_drop"] for r in lin_rows) / max(len(lin_rows), 1), 4),
    }
    return {"summary": summary, "per_layer": per_layer}


@torch.no_grad()
def probe_linear_axes_qwen4(model: nn.Module, tokenizer, pairs: List[Tuple[str, str, str]], name: str) -> Dict[str, object]:
    """Probe linear separability (AUC & half-split cosine) across all 40 layers (mean-pooled 4-stream HC)."""
    n_layers = len(get_layers(model))
    pos_texts = [
        apply_chat_safe(tokenizer, [{"role": "user", "content": q}, {"role": "assistant", "content": p}], add_generation_prompt=False)
        for q, p, _ in pairs
    ]
    neg_texts = [
        apply_chat_safe(tokenizer, [{"role": "user", "content": q}, {"role": "assistant", "content": n}], add_generation_prompt=False)
        for q, _, n in pairs
    ]

    def _collect(texts: List[str]) -> List[torch.Tensor]:
        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=160).to("cuda:0")
        finally:
            tokenizer.padding_side = prev_side
        last_idx = enc.attention_mask.sum(dim=1) - 1
        ar = torch.arange(len(texts), device="cuda:0")
        h, cm, pe, ple = prepare_layer_inputs(model, enc.input_ids, enc.attention_mask)
        vecs: List[torch.Tensor] = []
        for l_idx in range(n_layers):
            h = step_layer(model, l_idx, h, cm, pe, ple)
            # Collapse 4 hyper-connection streams [B, S, 4*2048] -> mean [B, 2048] at last token
            last_h = h.to("cuda:0")[ar, last_idx].reshape(len(texts), 4, -1).mean(dim=1).float().cpu()
            vecs.append(last_h)
        return vecs

    pos_vecs = _collect(pos_texts)
    neg_vecs = _collect(neg_texts)
    n_tr = len(pairs) // 2

    per_layer = []
    for l_idx in range(n_layers):
        diffs = pos_vecs[l_idx] - neg_vecs[l_idx]
        d_tr = diffs[:n_tr]
        d_te = diffs[n_tr:]
        v_tr = F.normalize(d_tr.mean(dim=0), dim=0)
        v_te = F.normalize(d_te.mean(dim=0), dim=0)
        cos_stab = float((v_tr @ v_te).item())
        auc = _roc_auc(pos_vecs[l_idx][n_tr:] @ v_tr, neg_vecs[l_idx][n_tr:] @ v_tr)
        per_layer.append({"layer": l_idx, "auc": round(auc, 4), "cos_stability": round(cos_stab, 4)})

    best = max(per_layer, key=lambda r: (r["auc"], r["cos_stability"]))
    return {"axis": name, "peak_layer": best["layer"], "peak_auc": best["auc"], "peak_cos": best["cos_stability"], "per_layer": per_layer}


def main():
    t0 = time.time()
    model, tok, meta = load_qwen4_gguf(device_mode="auto")
    static_mb = measure_static_vram_mb(model)
    mode = meta["device_mode"]

    print(f"[phase1] Loaded mode={mode}, static_vram={static_mb:.1f} MB", flush=True)
    voronoi = check_voronoi_cone_qwen4(model, tok)
    print(f"[phase1] Voronoi cone: n_gt_eos_self={voronoi['num_tokens_dot_gt_eos_self']} eos_self_dot={voronoi['eos_self_dot']}", flush=True)

    print("[phase1] Benchmarking Full-Backprop baseline (OOM / VRAM ceiling)...", flush=True)
    full_bp = benchmark_full_backprop_oom(model, tok, static_mb, seq_lens=(512, 1024))

    probes = _build_probes(tok)
    with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb) as guard:
        print("[phase1] Running Cartography (a) Factual Retrieval...", flush=True)
        factual = run_patching_suite_qwen4(model, tok, probes["factual"], run_perturbation=False)
        print("[phase1] Running Cartography (b) Code Syntax & API Binding...", flush=True)
        code = run_patching_suite_qwen4(model, tok, probes["code"], run_perturbation=False)
        print("[phase1] Running Cartography (c) Multi-Hop Reasoning & CoT...", flush=True)
        cot = run_patching_suite_qwen4(model, tok, probes["cot"], run_perturbation=True)
        print("[phase1] Probing (d) Preference & Uncensored Refusal Axes...", flush=True)
        pref_ax = probe_linear_axes_qwen4(model, tok, probes["pref_pairs"], "preference")
        ref_ax = probe_linear_axes_qwen4(model, tok, probes["refusal_pairs"], "refusal")

    # Recommend surgical full-attention + late layers for Phase 2-4
    full_attn_layers = [i for i, l in enumerate(get_layers(model)) if l.layer_type != "linear_attention"]
    sft_rec = sorted(set(factual["summary"]["top_mixer_recovery_layers"][:2] + code["summary"]["top_mixer_recovery_layers"][:2] + [full_attn_layers[-1]]))
    sft_rec = [l for l in sft_rec if l >= 15][:5] or full_attn_layers[-4:]
    dpo_rec = sorted(set([pref_ax["peak_layer"], ref_ax["peak_layer"]] + [r["layer"] for r in sorted(pref_ax["per_layer"], key=lambda x: x["auc"], reverse=True)[:3]]))[:4]
    rl_rec = sorted(set(cot["summary"]["top_mixer_recovery_layers"][:2] + code["summary"]["top_mixer_recovery_layers"][:2]))[:4]

    report = {
        "mode": mode,
        "static_vram_mb": round(static_mb, 2),
        "voronoi_cone": voronoi,
        "full_backprop_baselines": full_bp,
        "cartography_wall_sec": round(guard.metrics.wall_time_sec, 2),
        "cartography_peak_vram_mb": round(guard.metrics.peak_vram_mb, 2),
        "cartography_ovh_mb": round(guard.metrics.activation_vram_overhead_mb, 2),
        "factual_retrieval": factual,
        "code_api_binding": code,
        "multihop_cot": cot,
        "preference_axis": pref_ax,
        "refusal_axis": ref_ax,
        "recommended_targets": {"sft": sft_rec, "dpo": dpo_rec, "rl": rl_rec},
        "total_wall_sec": round(time.time() - t0, 2),
    }
    out_path = LAB_DIR / f"phase1_anatomy_cartography_{mode}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[phase1] DONE in {report['total_wall_sec']}s -> {out_path}", flush=True)
    print(f"[phase1] Factual full_vs_lin rec: {factual['summary']['mean_full_attn_mixer_recovery']} vs {factual['summary']['mean_linear_attn_mixer_recovery']}", flush=True)
    print(f"[phase1] Code full_vs_lin rec: {code['summary']['mean_full_attn_mixer_recovery']} vs {code['summary']['mean_linear_attn_mixer_recovery']}", flush=True)
    print(f"[phase1] CoT full_vs_lin rec: {cot['summary']['mean_full_attn_mixer_recovery']} vs {cot['summary']['mean_linear_attn_mixer_recovery']}", flush=True)
    print(f"[phase1] Pref peak L{pref_ax['peak_layer']} auc={pref_ax['peak_auc']} cos={pref_ax['peak_cos']}", flush=True)
    print(f"[phase1] Refusal peak L{ref_ax['peak_layer']} auc={ref_ax['peak_auc']} cos={ref_ax['peak_cos']}", flush=True)
    print(f"[phase1] Recommended targets: {report['recommended_targets']}", flush=True)


if __name__ == "__main__":
    main()
