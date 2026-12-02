"""Iteration 19 Blindness Removal Diagnostic on 8-bit Ornith-1.0-9B (seed=42).

1. Prints exact code_api generations & Python tracebacks for InContext_Oracle vs O(1) SFT (2-task extraction).
2. Isolates Iter 5 -> Iter 18 bio_logic regression (lambda_neg_kl=5.0 vs 1.25 with identical extraction).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from guards import NoBackpropGuard, cleanup_cuda
from unified_model_utils import load_model_by_scale
from universal_benchmark import get_domain_batch, load_smoltalk_disjoint
from universal_eval import (
    LAB_DIR,
    SYS_CODE,
    batched_greedy_generate,
    evaluate_domain,
    evaluate_shared_retention,
    format_prompts,
    get_shared_base_reference,
)
from universal_sandbox import run_code_in_sandbox
from universal_sft import synthesize_universal_o1_sft


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 42
    model, tokenizer, spec = load_model_by_scale("large", device=device)
    cal_texts, kl_texts = load_smoltalk_disjoint(tokenizer, "large", n_cal=128, n_kl=64, cal_seed=42)
    _ = get_shared_base_reference(model, tokenizer, spec, device)
    sft_layers = [19, 23, 27, 31]

    # 1. Code API: InContext_Oracle vs O(1) SFT (using cached 2-task extraction from extraction_cache_large.json)
    d1 = get_domain_batch("code_api", seed)
    prefix = f"Reference Document:\n{d1['doc_text']}"
    c_prompts_oracle = format_prompts(tokenizer, [x["prompt"] for x in d1["code_tasks"]], SYS_CODE, prefix_context=prefix)
    c_preds_oracle = batched_greedy_generate(model, tokenizer, c_prompts_oracle, device, batch_size=2, max_new_tokens=220)

    print("\n=== [DIAG 1A] InContext_Oracle on code_api (seed=42) ===", flush=True)
    oracle_results = []
    for t, pr in zip(d1["code_tasks"], c_preds_oracle):
        res = run_code_in_sandbox(
            pr, t["test_code"], expected_fn=t["fn_name"],
            mock_module_name=d1["mock_module_name"], mock_module_source=d1["mock_module_source"],
        )
        oracle_results.append({"id": t["id"], "fn": t["fn_name"], "passed": res.passed, "err": res.error_type, "msg": res.message, "code": res.extracted_code})
        print(f"Task {t['id']} ({t['fn_name']}): passed={res.passed} err={res.error_type}")
        if not res.passed:
            print("  Oracle code:\n" + res.extracted_code)
            print("  Traceback:\n" + res.message)

    # Run O(1) SFT on code_api with existing extraction cache (2 tasks) to inspect exact failures
    torch.manual_seed(seed)
    with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_c:
        mgr_c, diag_c = synthesize_universal_o1_sft(
            model, tokenizer, spec, d1["doc_text"], cal_texts, sft_layers, device,
            mock_module_name=d1["mock_module_name"], mock_module_source=d1["mock_module_source"],
            lambda_neg_kl=5.0, steps_per_layer=10,
        )
    c_prompts_sft = format_prompts(tokenizer, [x["prompt"] for x in d1["code_tasks"]], SYS_CODE, prefix_context=None)
    c_preds_sft = batched_greedy_generate(model, tokenizer, c_prompts_sft, device, batch_size=6, max_new_tokens=220)

    print("\n=== [DIAG 1B] O(1) SFT (2-task extraction, neg_kl=5.0) on code_api (seed=42) ===", flush=True)
    sft_code_results = []
    for t, pr in zip(d1["code_tasks"], c_preds_sft):
        res = run_code_in_sandbox(
            pr, t["test_code"], expected_fn=t["fn_name"],
            mock_module_name=d1["mock_module_name"], mock_module_source=d1["mock_module_source"],
        )
        sft_code_results.append({"id": t["id"], "fn": t["fn_name"], "passed": res.passed, "err": res.error_type, "msg": res.message, "code": res.extracted_code})
        print(f"Task {t['id']} ({t['fn_name']}): passed={res.passed} err={res.error_type}")
        print("  SFT code:\n" + (res.extracted_code or pr[:300]))
        if not res.passed:
            print("  Traceback:\n" + res.message)

    d1_eval = evaluate_domain(model, tokenizer, spec, "code_api", seed, device, prefix_doc=False, lora_manager=mgr_c)
    print(f"Code API summary: {d1_eval} | layer_logs={diag_c['layer_logs']}", flush=True)
    mgr_c.uninstall()
    cleanup_cuda()

    # 2. Isolate Iter 5 -> Iter 18 bio_logic regression: neg_kl=5.0 vs neg_kl=1.25 (same extraction!)
    d3 = get_domain_batch("bio_logic", seed)
    bio_ablation = {}
    for neg_w in (5.0, 1.25):
        torch.manual_seed(seed)
        with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_b:
            mgr_b, diag_b = synthesize_universal_o1_sft(
                model, tokenizer, spec, d3["doc_text"], cal_texts, sft_layers, device,
                lambda_neg_kl=neg_w, steps_per_layer=10,
            )
        ev_b = evaluate_domain(model, tokenizer, spec, "bio_logic", seed, device, prefix_doc=False, lora_manager=mgr_b)
        ret_b = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=mgr_b, compute_kl=True)
        print(f"\n=== [DIAG 2] bio_logic neg_kl={neg_w} ===\n  eval={ev_b}\n  ret={ret_b}\n  layers={diag_b['layer_logs']}", flush=True)
        bio_ablation[str(neg_w)] = {"eval": ev_b, "ret": ret_b, "diag": diag_b, "ovh_mb": round(g_b.metrics.activation_vram_overhead_mb, 2)}
        mgr_b.uninstall()
        cleanup_cuda()

    out = {
        "oracle_code": oracle_results,
        "sft_code": sft_code_results,
        "sft_code_eval": d1_eval,
        "sft_code_diag": diag_c,
        "bio_ablation": bio_ablation,
    }
    out_path = LAB_DIR / "diag_iter19_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
