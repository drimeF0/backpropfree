"""Milestone 3. Frozen SFT followed by single-layer detached DPO, on both seeds."""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import torch

from guards import NoBackpropGuard, cleanup_cuda
from o1_dpo import synthesize_o1_resskip_dpo
from unified_model_utils import load_model_by_scale
from universal_benchmark import DOMAINS, SEEDS, get_domain_batch, load_smoltalk_disjoint
from universal_eval import (
    LAB_DIR,
    CompositeLoRAManager,
    append_universal_record,
    evaluate_domain,
    evaluate_dpo_preferences,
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
        "dpo_layers": [23, 27, 31] if scale == "large" else [24, 26, 28, 30],
        "rl_layers": [19, 23, 27] if scale == "large" else [20, 24, 28, 30],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary_path = LAB_DIR / "milestone3_dpo_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    scales = ["small", "large"] if args.scale == "both" else [args.scale]
    for sc in scales:
        print(f"\n=== Milestone 3 DPO Alignment: scale={sc} ===", flush=True)
        model, tokenizer, spec = load_model_by_scale(sc, device=device)
        cal_texts, kl_texts = load_smoltalk_disjoint(tokenizer, sc, n_cal=128, n_kl=64, cal_seed=42)
        _ = get_shared_base_reference(model, tokenizer, spec, device)
        targets = _load_carto_targets(sc)
        dpo_layers = list(targets["dpo_layers"])
        sft_layers = list(targets["sft_layers"])

        stack_res = summary.setdefault(sc, {}).setdefault("iter_20_grounded_sft_plus_o1_dpo", {})
        measured_sft = json.loads((LAB_DIR / "milestone2_sft_summary.json").read_text())[sc]["iter_19_execution_grounded_o1"]["seeds"]
        for seed in args.seeds:
            stack_res.setdefault(str(seed), {})
            for dom in args.domains:
                cleanup_cuda()
                torch.manual_seed(seed)
                batch = get_domain_batch(dom, seed)
                with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_sft:
                    mgr_sft, diag_sft = synthesize_universal_o1_sft(
                        model, tokenizer, spec, batch["doc_text"], cal_texts, sft_layers, device,
                        mock_module_name=batch.get("mock_module_name"), mock_module_source=batch.get("mock_module_source"),
                        use_sft_cache=True, save_sft_cache=True,
                    )
                if diag_sft.get("adapter_sha256") != measured_sft[str(seed)][dom]["synthesis"]["adapter_sha256"]:
                    raise RuntimeError("Loaded SFT factors do not match the measured M2 baseline")
                with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb, max_overhead_bytes=2_500_000_000) as g_dpo:
                    mgr_dpo, diag_dpo = synthesize_o1_resskip_dpo(
                        model, tokenizer, spec, batch["pref_train"], cal_texts, dpo_layers, device,
                        existing_mgr=mgr_sft,
                    )
                comp_mgr = CompositeLoRAManager([mgr_sft, mgr_dpo])
                d_ev = evaluate_domain(model, tokenizer, spec, dom, seed, device, prefix_doc=False, lora_manager=comp_mgr)
                p_ev = evaluate_dpo_preferences(model, tokenizer, spec, batch["pref_eval"], device, lora_manager=comp_mgr)
                r_ev = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=comp_mgr, compute_kl=True)
                stack_res[str(seed)][dom] = {
                    "domain_eval": d_ev,
                    "pref_eval": p_ev,
                    "shared_retention": r_ev,
                    "sft_diag": diag_sft,
                    "dpo_diag": diag_dpo,
                    "activation_overhead_mib": g_dpo.metrics.activation_vram_overhead_mb,
                }
                append_universal_record(
                    20, "M3", f"SFT_plus_O1_DPO_{dom}", sc, seed,
                    stack_res[str(seed)][dom], g_dpo.metrics,
                    anti_cheat={"max_loss_terms": 4, "manual_anchors": False, "regex_extraction": False},
                )
                print(
                    f"  [Iter 20 SFT->O1_DPO {sc} s={seed} {dom}] dom={d_ev} | pref={p_ev} | ret={r_ev}",
                    flush=True,
                )
                comp_mgr.uninstall()
                cleanup_cuda()

                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        del model
        cleanup_cuda()

    print(f"\nSaved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
