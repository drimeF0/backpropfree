"""Milestone 4 (Iters 14-20) Runner: O(1)-Depth & 0-Backprop Verifiable-Reward RL over SFT.

Starts from Milestone 2 SFT-injected model (facts/API in weights), generates G=8 rollouts under no_grad(),
scores via deterministic verifier (2s sandbox unit tests or exact deduced pattern match), and compares:
  - (a) Single-Layer Detached GRPO (x_in.detach() + cached ref_logps KL, <= 4 terms)
  - (b) 0-Backprop Advantage-Weighted Null-Space Ridge RL (pure torch.no_grad())
Both targeted to Reasoning Layers from Milestone 1 skill_cartography.json across seeds [42, 1337].
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import torch

from guards import NoBackpropGuard, cleanup_cuda
from o1_verifiable_rl import (
    sample_and_verify_rl_rollouts,
    synthesize_o1_detached_grpo,
    synthesize_zero_backprop_adv_ridge_rl,
)
from unified_model_utils import load_model_by_scale
from universal_benchmark import DOMAINS, SEEDS, get_domain_batch, load_smoltalk_disjoint
from universal_eval import (
    LAB_DIR,
    CompositeLoRAManager,
    append_universal_record,
    evaluate_domain,
    evaluate_shared_retention,
    get_shared_base_reference,
)
from universal_sft import synthesize_universal_o1_sft


def _load_carto_targets(scale: str) -> Dict[str, List[int]]:
    atlas_path = LAB_DIR / "skill_cartography.json"
    if atlas_path.exists():
        atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
        if scale in atlas:
            return atlas[scale]["capability_map"]["recommended_targets"]
    return {
        "sft_layers": [23, 27, 31] if scale == "large" else [25, 27, 29, 31],
        "rl_layers": [19, 23, 27] if scale == "large" else [20, 24, 28, 30],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary_path = LAB_DIR / "milestone4_rl_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    scales = ["small", "large"] if args.scale == "both" else [args.scale]
    for sc in scales:
        print(f"\n=== Milestone 4 Verifiable RL: scale={sc} ===", flush=True)
        model, tokenizer, spec = load_model_by_scale(sc, device=device)
        cal_texts, kl_texts = load_smoltalk_disjoint(tokenizer, sc, n_cal=128, n_kl=64, cal_seed=42)
        _ = get_shared_base_reference(model, tokenizer, spec, device)
        targets = _load_carto_targets(sc)
        sft_layers = list(targets["sft_layers"])
        rl_layers = list(targets["rl_layers"])

        sc_out = summary.setdefault(sc, {}).setdefault("iter_21_22_grounded",
            {"sft_layers": sft_layers, "rl_layers": rl_layers, "seeds": {}})

        measured_sft = json.loads((LAB_DIR / "milestone2_sft_summary.json").read_text())[sc]["iter_19_execution_grounded_o1"]["seeds"]
        for seed in args.seeds:
            sc_out["seeds"].setdefault(str(seed), {})
            for dom in args.domains:
                cleanup_cuda()
                torch.manual_seed(seed)
                batch = get_domain_batch(dom, seed)
                mock_name = batch.get("mock_module_name")
                mock_src = batch.get("mock_module_source")

                # Start from clean SFT-injected model
                with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_sft:
                    mgr_sft, diag_sft = synthesize_universal_o1_sft(
                        model, tokenizer, spec, batch["doc_text"], cal_texts, sft_layers, device,
                        mock_module_name=mock_name, mock_module_source=mock_src,
                        use_sft_cache=True, save_sft_cache=True,
                    )
                if diag_sft.get("adapter_sha256") != measured_sft[str(seed)][dom]["synthesis"]["adapter_sha256"]:
                    raise RuntimeError("Loaded SFT factors do not match the measured M2 baseline")
                sft_dom = evaluate_domain(model, tokenizer, spec, dom, seed, device, prefix_doc=False, lora_manager=mgr_sft, measure_pass8=(dom == "code_api"))
                sft_ret = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=mgr_sft, compute_kl=True)
                print(f"  [M4 Pre-RL SFT {sc} s={seed} {dom}] dom={sft_dom} | ret={sft_ret}", flush=True)

                # Sample & verify shared rollout batch ONCE under frozen SFT policy for clean A/B comparison
                mgr_sft.set_all_active(True)
                with NoBackpropGuard(model, regime="no_grad", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_roll:
                    shared_rollouts = sample_and_verify_rl_rollouts(
                        model, tokenizer, spec, batch["rl_train_tasks"], device,
                        group_size=8, mock_module_name=mock_name, mock_module_source=mock_src, seed=seed,
                    )


                # Rule (a): Single-Layer Detached GRPO
                with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_grpo:
                    mgr_grpo, diag_grpo = synthesize_o1_detached_grpo(
                        model, tokenizer, spec, batch["rl_train_tasks"], cal_texts, rl_layers, device,
                        mock_module_name=mock_name, mock_module_source=mock_src,
                        existing_mgr=mgr_sft, seed=seed, precomputed_rollouts=shared_rollouts,
                    )
                comp_grpo = CompositeLoRAManager([mgr_sft, mgr_grpo])
                grpo_dom = evaluate_domain(model, tokenizer, spec, dom, seed, device, prefix_doc=False, lora_manager=comp_grpo, measure_pass8=(dom == "code_api"))
                grpo_ret = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=comp_grpo, compute_kl=True)
                print(f"  [Iter 21 O1_Detached_GRPO {sc} s={seed} {dom}] dom={grpo_dom} | ret={grpo_ret} | stats={diag_grpo.get('rollout_stats')}", flush=True)
                append_universal_record(
                    21, "M4", f"SFT_plus_O1_Detached_GRPO_{dom}", sc, seed,
                    {"pre_sft_domain": sft_dom, "post_rl_domain": grpo_dom, "shared_retention": grpo_ret, "rl_diag": diag_grpo},
                    g_grpo.metrics, anti_cheat={"max_loss_terms": 4, "manual_anchors": False, "regex_extraction": False},
                )
                if mgr_grpo is not None:
                    mgr_grpo.uninstall()
                cleanup_cuda()

                # Rule (b): 0-Backprop Advantage-Weighted Null-Space Ridge RL (on same SFT base!)
                mgr_sft.set_all_active(True)
                with NoBackpropGuard(model, regime="no_grad", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_zb:
                    mgr_zb, diag_zb = synthesize_zero_backprop_adv_ridge_rl(
                        model, tokenizer, spec, batch["rl_train_tasks"], cal_texts, rl_layers, device,
                        mock_module_name=mock_name, mock_module_source=mock_src,
                        existing_mgr=mgr_sft, seed=seed, precomputed_rollouts=shared_rollouts,
                    )
                comp_zb = CompositeLoRAManager([mgr_sft, mgr_zb])
                zb_dom = evaluate_domain(model, tokenizer, spec, dom, seed, device, prefix_doc=False, lora_manager=comp_zb, measure_pass8=(dom == "code_api"))
                zb_ret = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=comp_zb, compute_kl=True)
                print(f"  [Iter 22 0Backprop_AdvRidge_RL {sc} s={seed} {dom}] dom={zb_dom} | ret={zb_ret} | stats={diag_zb.get('rollout_stats')}", flush=True)
                append_universal_record(
                    22, "M4", f"SFT_plus_0Backprop_AdvRidge_RL_{dom}", sc, seed,
                    {"pre_sft_domain": sft_dom, "post_rl_domain": zb_dom, "shared_retention": zb_ret, "rl_diag": diag_zb},
                    g_zb.metrics, anti_cheat={"max_loss_terms": 1, "manual_anchors": False, "regex_extraction": False},
                )

                sc_out["seeds"][str(seed)][dom] = {
                    "rollout_overhead_mib": g_roll.metrics.activation_vram_overhead_mb,
                    "sft_baseline": {"domain": sft_dom, "retention": sft_ret},
                    "o1_detached_grpo": {"domain": grpo_dom, "retention": grpo_ret, "diag": diag_grpo, "ovh_mb": round(g_grpo.metrics.activation_vram_overhead_mb, 2)},
                    "zero_backprop_adv_ridge": {"domain": zb_dom, "retention": zb_ret, "diag": diag_zb, "ovh_mb": round(g_zb.metrics.activation_vram_overhead_mb, 2)},
                }
                comp_zb.uninstall()
                cleanup_cuda()

                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        del model
        cleanup_cuda()

    print(f"\nSaved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
