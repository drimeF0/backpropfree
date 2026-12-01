"""Iteration 7 runner: Long-Context Raw-Chunk O(1) SFT (domain-agnostic chunk distillation).

Adds evenly spaced 64-token -> 128-token raw document continuations on top of the
model-self-extracted QA/task items, still <= 4 loss terms, zero regex parsing,
zero hand-curated anchors.  Outputs a versioned SFT cache (`*_lrN.pt`) so it never
overwrites the standard M2 cache used by the DPO/RL stacks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import torch

from guards import NoBackpropGuard, cleanup_cuda
from unified_model_utils import load_model_by_scale
from universal_benchmark import DOMAINS, get_domain_batch, load_smoltalk_disjoint
from universal_eval import (
    LAB_DIR,
    append_universal_record,
    evaluate_domain,
    evaluate_shared_retention,
    get_shared_base_reference,
)
from universal_sft import synthesize_universal_o1_sft


def _target_layers(scale: str) -> List[int]:
    atlas_path = LAB_DIR / "skill_cartography.json"
    if atlas_path.exists():
        atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
        if scale in atlas:
            return list(atlas[scale]["capability_map"]["recommended_targets"]["sft_layers"])
    return [23, 27, 31] if scale == "large" else [25, 27, 29, 31]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large"), required=True)
    parser.add_argument("--domains", nargs="+", default=list(DOMAINS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, spec = load_model_by_scale(args.scale, device=device)
    cal_texts, kl_texts = load_smoltalk_disjoint(tokenizer, args.scale, n_cal=128, n_kl=64, cal_seed=42)
    _ = get_shared_base_reference(model, tokenizer, spec, device)
    layers = _target_layers(args.scale)

    for seed in args.seeds:
        for dom in args.domains:
            cleanup_cuda()
            batch = get_domain_batch(dom, seed)
            with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=spec.static_vram_mb) as guard:
                mgr, diag = synthesize_universal_o1_sft(
                    model, tokenizer, spec, batch["doc_text"], cal_texts, layers, device,
                    steps_per_layer=(args.steps or None),
                    save_sft_cache=True,
                    long_raw_windows=args.windows,
                )
            d_eval = evaluate_domain(model, tokenizer, spec, dom, seed, device, prefix_doc=False, lora_manager=mgr)
            r_eval = evaluate_shared_retention(model, tokenizer, spec, kl_texts, device, lora_manager=mgr, compute_kl=True)
            payload = {"domain_eval": d_eval, "shared_retention": r_eval, "synthesis": diag}
            append_universal_record(
                7, "M2", f"LongRawChunk_O1_SFT_{dom}", spec.scale, seed, payload, guard.metrics,
                anti_cheat={"max_loss_terms": 4, "manual_anchors": False, "regex_extraction": False},
                status="measured",
            )
            print(
                f"  [Iter 7 LongRawChunk {spec.scale} s={seed} {dom}] dom={d_eval} | ret={r_eval} "
                f"| ovh={guard.metrics.activation_vram_overhead_mb:.1f}MB t={guard.metrics.wall_time_sec:.1f}s",
                flush=True,
            )
            print(f"  [Iter 7 ext] {diag.get('extraction')} layers={diag.get('layer_logs')}", flush=True)
            mgr.uninstall()
            cleanup_cuda()

    print("done", flush=True)


if __name__ == "__main__":
    main()
