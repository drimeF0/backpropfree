"""Iteration 20: Test Mechanism 1 & 4 (On-Policy In-Context Oracle Distillation + Layer-Matched Hidden Alignment)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from guards import NoBackpropGuard, cleanup_cuda
from o1_oracle_distill import synthesize_oracle_distill_sft
from unified_model_utils import load_model_by_scale
from universal_benchmark import DOMAINS, SEEDS, get_domain_batch, load_smoltalk_disjoint
from universal_eval import (
    LAB_DIR,
    evaluate_domain,
    evaluate_shared_retention,
    get_shared_base_reference,
)


def _load_sft_layers(scale: str):
    atlas = json.loads((LAB_DIR / "skill_cartography.json").read_text(encoding="utf-8"))
    return list(atlas[scale]["capability_map"]["recommended_targets"]["sft_layers"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large"), default="large")
    parser.add_argument("--iter", type=int, default=21)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, spec = load_model_by_scale(args.scale, device=device)
    cal_texts, kl_texts = load_smoltalk_disjoint(tokenizer, args.scale, n_cal=128, n_kl=64, cal_seed=42)
    _ = get_shared_base_reference(model, tokenizer, spec, device)
    sft_layers = _load_sft_layers(args.scale)

    log_path = LAB_DIR / "experiments_sft_rl.jsonl"
    out_path = LAB_DIR / f"iter{args.iter}_oracle_distill_{args.scale}.json"
    summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for seed in args.seeds:
        summary.setdefault(str(seed), {})
        for dom in args.domains:
            cleanup_cuda()
            torch.manual_seed(seed)
            batch = get_domain_batch(dom, seed)
            mock = {k: batch.get(k) for k in ("mock_module_name", "mock_module_source")}
            print(f"\n=== [Iter {args.iter} OracleDistill {args.scale} s={seed} {dom}] ===", flush=True)
            with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as guard:
                mgr, diag = synthesize_oracle_distill_sft(
                    model, tokenizer, spec, batch["doc_text"], cal_texts, sft_layers, device,
                    save_sft_cache=True, **mock,
                )
            d_eval = evaluate_domain(model, tokenizer, spec, dom, seed, device, prefix_doc=False, lora_manager=mgr, measure_pass8=(dom == "code_api"))
            r_eval = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=mgr, compute_kl=True)
            payload = {
                "domain_eval": d_eval,
                "shared_retention": r_eval,
                "synthesis": diag,
                "activation_overhead_mib": round(guard.metrics.activation_vram_overhead_mb, 2),
                "wall_time_sec": round(guard.metrics.wall_time_sec, 2),
            }
            summary[str(seed)][dom] = payload
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

            rec = {
                "iteration": args.iter,
                "milestone": "M2_OracleDistill",
                "method": f"OracleDistill_LayerMatched_{dom}",
                "scale": args.scale,
                "seed": seed,
                "status": "measured",
                "metrics": payload,
                "anti_cheat": {
                    "max_loss_terms": 4,
                    "manual_anchors": False,
                    "regex_extraction": False,
                    "exact_same_hyperparams_all_domains": True,
                },
                "efficiency": {
                    "peak_vram_mb": round(guard.metrics.peak_vram_mb, 2),
                    "static_vram_mb": round(guard.metrics.static_vram_mb, 2),
                    "activation_vram_overhead_mb": round(guard.metrics.activation_vram_overhead_mb, 2),
                    "wall_time_sec": round(guard.metrics.wall_time_sec, 2),
                    "uses_full_backprop": False,
                    "regime": "single_layer_isolated",
                },
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            print(
                f"  [RESULT s={seed} {dom}] dom={d_eval} | ret={r_eval} | ovh={guard.metrics.activation_vram_overhead_mb:.1f}MB t={guard.metrics.wall_time_sec:.1f}s",
                flush=True,
            )
            mgr.uninstall()
            cleanup_cuda()


if __name__ == "__main__":
    main()
