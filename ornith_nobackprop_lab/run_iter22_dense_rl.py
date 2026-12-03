"""Iteration 22-23 Runner: Dense Programmatic Shaping + Hint-Curriculum GRPO vs Joint Subspace-MeZO RL."""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import torch

from guards import NoBackpropGuard, cleanup_cuda
from o1_dense_rl import sample_dense_curriculum_rollouts, synthesize_subspace_mezo_rl
from o1_oracle_distill import extract_oracle_training_items, synthesize_oracle_distill_sft
from o1_verifiable_rl import synthesize_o1_detached_grpo
from unified_model_utils import load_model_by_scale
from universal_benchmark import DOMAINS, SEEDS, get_domain_batch, load_smoltalk_disjoint
from universal_eval import (
    LAB_DIR,
    CompositeLoRAManager,
    evaluate_domain,
    evaluate_shared_retention,
    get_shared_base_reference,
)


def _load_carto_targets(scale: str) -> Dict[str, List[int]]:
    atlas = json.loads((LAB_DIR / "skill_cartography.json").read_text(encoding="utf-8"))
    return atlas[scale]["capability_map"]["recommended_targets"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large"), default="large")
    parser.add_argument("--iter", type=int, default=22)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, spec = load_model_by_scale(args.scale, device=device)
    cal_texts, kl_texts = load_smoltalk_disjoint(tokenizer, args.scale, n_cal=128, n_kl=64, cal_seed=42)
    _ = get_shared_base_reference(model, tokenizer, spec, device)
    targets = _load_carto_targets(args.scale)
    sft_layers = list(targets["sft_layers"])
    raw_rl = list(targets["rl_layers"])
    rl_layers = sorted(set(raw_rl[-2:] + [sft_layers[-1]])) if sft_layers[-1] not in raw_rl else raw_rl

    log_path = LAB_DIR / "experiments_sft_rl.jsonl"
    out_path = LAB_DIR / f"iter{args.iter}_dense_rl_{args.scale}.json"
    summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for seed in args.seeds:
        summary.setdefault(str(seed), {})
        for dom in args.domains:
            cleanup_cuda()
            torch.manual_seed(seed)
            batch = get_domain_batch(dom, seed)
            mock_name = batch.get("mock_module_name")
            mock_src = batch.get("mock_module_source")

            with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_sft:
                mgr_sft, diag_sft = synthesize_oracle_distill_sft(
                    model, tokenizer, spec, batch["doc_text"], cal_texts, sft_layers, device,
                    mock_module_name=mock_name, mock_module_source=mock_src,
                    use_sft_cache=True, save_sft_cache=True,
                )
            train_items, _ = extract_oracle_training_items(
                model, tokenizer, spec, batch["doc_text"], device,
                mock_module_name=mock_name, mock_module_source=mock_src, use_cache=True,
            )

            sft_dom = evaluate_domain(model, tokenizer, spec, dom, seed, device, prefix_doc=False, lora_manager=mgr_sft, measure_pass8=(dom == "code_api"))
            sft_ret = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=mgr_sft, compute_kl=True)
            print(f"\n[M4 Pre-RL SFT {args.scale} s={seed} {dom}] dom={sft_dom} | ret={sft_ret}", flush=True)

            mgr_sft.set_all_active(True)
            with NoBackpropGuard(model, regime="no_grad", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_roll:
                shared_rollouts = sample_dense_curriculum_rollouts(
                    model, tokenizer, spec, batch["rl_train_tasks"], device,
                    group_size=8, mock_module_name=mock_name, mock_module_source=mock_src,
                    reasoning_cues=train_items if not mock_src else None, seed=seed,
                )
            print(f"  [Rollouts {dom}] {shared_rollouts[1]}", flush=True)

            # Rule (a): Single-Layer Detached Dense-GRPO
            with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_grpo:
                mgr_grpo, diag_grpo = synthesize_o1_detached_grpo(
                    model, tokenizer, spec, batch["rl_train_tasks"], cal_texts, rl_layers, device,
                    mock_module_name=mock_name, mock_module_source=mock_src,
                    existing_mgr=mgr_sft, seed=seed, precomputed_rollouts=shared_rollouts,
                )
            comp_grpo = CompositeLoRAManager([mgr_sft, mgr_grpo])
            grpo_dom = evaluate_domain(model, tokenizer, spec, dom, seed, device, prefix_doc=False, lora_manager=comp_grpo, measure_pass8=(dom == "code_api"))
            grpo_ret = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=comp_grpo, compute_kl=True)
            print(f"  [Rule (a) Detached Dense-GRPO {args.scale} s={seed} {dom}] dom={grpo_dom} | ret={grpo_ret}", flush=True)
            if mgr_grpo is not None:
                mgr_grpo.uninstall()
            cleanup_cuda()

            # Rule (b): Pure no_grad Joint Subspace-MeZO GRPO
            mgr_sft.set_all_active(True)
            with NoBackpropGuard(model, regime="no_grad", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_mezo:
                mgr_mezo, diag_mezo = synthesize_subspace_mezo_rl(
                    model, tokenizer, spec, batch["rl_train_tasks"], cal_texts, rl_layers, device,
                    mock_module_name=mock_name, mock_module_source=mock_src,
                    existing_mgr=mgr_sft, seed=seed, precomputed_rollouts=shared_rollouts,
                )
            comp_mezo = CompositeLoRAManager([mgr_sft, mgr_mezo])
            mezo_dom = evaluate_domain(model, tokenizer, spec, dom, seed, device, prefix_doc=False, lora_manager=comp_mezo, measure_pass8=(dom == "code_api"))
            mezo_ret = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=comp_mezo, compute_kl=True)
            print(f"  [Rule (b) Subspace-MeZO GRPO {args.scale} s={seed} {dom}] dom={mezo_dom} | ret={mezo_ret}", flush=True)
            comp_mezo.uninstall()
            cleanup_cuda()

            cell = {
                "rollout_stats": shared_rollouts[1],
                "rollout_ovh_mb": round(g_roll.metrics.activation_vram_overhead_mb, 2),
                "sft_baseline": {"domain": sft_dom, "retention": sft_ret},
                "detached_dense_grpo": {
                    "domain": grpo_dom, "retention": grpo_ret, "diag": diag_grpo,
                    "ovh_mb": round(g_grpo.metrics.activation_vram_overhead_mb, 2),
                    "wall_sec": round(g_grpo.metrics.wall_time_sec, 2),
                },
                "subspace_mezo_grpo": {
                    "domain": mezo_dom, "retention": mezo_ret, "diag": diag_mezo,
                    "ovh_mb": round(g_mezo.metrics.activation_vram_overhead_mb, 2),
                    "wall_sec": round(g_mezo.metrics.wall_time_sec, 2),
                },
            }
            summary[str(seed)][dom] = cell
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

            for rname, rdata, gm in (
                ("Detached_Dense_GRPO", cell["detached_dense_grpo"], g_grpo.metrics),
                ("Subspace_MeZO_GRPO", cell["subspace_mezo_grpo"], g_mezo.metrics),
            ):
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "iteration": args.iter,
                        "milestone": "M4_DenseRL",
                        "method": f"{rname}_{dom}",
                        "scale": args.scale,
                        "seed": seed,
                        "status": "measured",
                        "metrics": {"pre_sft": sft_dom, "post_rl": rdata["domain"], "retention": rdata["retention"], "rollouts": shared_rollouts[1]},
                        "anti_cheat": {"max_loss_terms": 4, "manual_anchors": False, "regex_extraction": False},
                        "efficiency": {
                            "activation_vram_overhead_mb": round(gm.activation_vram_overhead_mb, 2),
                            "wall_time_sec": round(gm.wall_time_sec, 2),
                            "uses_full_backprop": False,
                            "regime": gm.regime,
                        },
                    }) + "\n")


if __name__ == "__main__":
    main()
