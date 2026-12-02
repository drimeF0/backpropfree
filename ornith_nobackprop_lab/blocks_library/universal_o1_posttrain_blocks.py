"""Universal O(1)-Depth Post-Training Blocks (`SmolLM2-360M` & 8-bit `Ornith-1.0-9B`).

Promoted Agent #3 blocks for the full SFT -> DPO -> Verifiable-RL stack.  Every
block obeys the mission's hard constraints:

  - at most 4 loss/regularization terms (the 0-backprop Ridge variants use 1-2);
  - no hand-curated anchors (calibration is a disjoint `smol-smoltalk` split);
  - no regex parsing of the source document (model self-extraction only);
  - executable 2s `assert`-based code sandbox for evaluation;
  - strictly single-layer isolated autograd (`x_in.detach()`) or pure `no_grad`;
  - `rank <= 16`, fp16/8-bit friendly, fits a 15 GiB T4 next to the 8-bit 9B.

The wrappers are intentionally thin: they pin the published hyperparameters and
the Milestone-1 cartography target layers, but call the same implementations used
in `run_milestone2_sft.py`, `run_milestone3_dpo.py`, and `run_milestone4_rl.py`.

Public API:
    - universal_o1_sft
    - universal_zero_backprop_sft
    - universal_o1_dpo
    - universal_zero_backprop_dpo
    - universal_o1_grpo
    - universal_zero_backprop_rl
    - target_layers_for
    - BLOCK_SPECS
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_LAB_DIR = Path(__file__).resolve().parent.parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

from o1_dpo import (  # noqa: E402
    synthesize_o1_resskip_dpo,
    synthesize_zero_backprop_contrastive_dpo,
)
from o1_verifiable_rl import (  # noqa: E402
    synthesize_o1_detached_grpo,
    synthesize_zero_backprop_adv_ridge_rl,
)
from universal_sft import (  # noqa: E402
    synthesize_universal_o1_sft,
    synthesize_zero_backprop_ridge_sft,
)

LORA_RANK = 16

# Milestone-1 cartography recommendations (`skill_cartography.json`).
TARGET_LAYERS: Dict[str, Dict[str, List[int]]] = {
    "small": {
        "sft": [23, 25, 27, 29, 31],
        "dpo": [14, 16, 18, 21],
        "rl": [27, 29, 30, 31],
    },
    "large": {
        "sft": [19, 23, 27, 31],
        "dpo": [18, 20, 21, 26],
        "rl": [15, 19, 23, 27],
    },
}

# Historical measurements (pre-execution-grounding methods) from `experiments_universal.jsonl` (seed 42 unless noted).
BLOCK_SPECS: Dict[str, Dict[str, object]] = {
    "o1_sft": {
        "regime": "single_layer_isolated",
        "extraction": "fields|v6; separately generated tasks, solutions and assertions for executed exercises and full-document reasoning refinement",
        "negative_kl": "frozen base on smol-smoltalk and subject-replacement questions",
        "loss_terms": 4,
        "uses_full_backprop": False,
        "small": {"activation_overhead_mb": 402.4, "retention": 0.875, "kl": 0.0259},
        "large": {"activation_overhead_mb": 1286.1, "retention": 1.0, "kl": 0.0161},
        "honest_status": (
            "fits both scales and preserves the base (9B real anchors 0.96-1.0, "
            "KL <= 0.03), but code pass@1 remains 0.0; the 9B code gate is NOT met."
        ),
    },
    "zero_backprop_sft": {
        "regime": "no_grad",
        "loss_terms": 1,
        "uses_full_backprop": False,
        "small": {"activation_overhead_mb": 291.8, "retention": 0.9822, "kl": 0.0056},
        "honest_status": "near-zero KL, no measurable task injection (negative control).",
    },
    "o1_dpo": {
        "regime": "single_layer_isolated",
        "loss_terms": 4,
        "uses_full_backprop": False,
        "small": {"activation_overhead_mb": 266.0, "implicit_win": 0.944, "kl": 0.0016},
        "large": {"activation_overhead_mb": 1010.0, "implicit_win": 0.833, "kl": 0.0089},
        "honest_status": (
            "9B full-backprop DPO OOMs at 14.6 GB even with checkpointing; the O(1) "
            "variant fits at ~1.0 GB overhead and improves implicit win-rate."
        ),
    },
    "zero_backprop_dpo": {
        "regime": "no_grad",
        "loss_terms": 2,
        "uses_full_backprop": False,
        "small": {"activation_overhead_mb": 278.0, "implicit_win": 0.833, "kl": 0.000085},
        "honest_status": "memory-safe preference steering; smaller margin than O(1) DPO.",
    },
    "o1_grpo": {
        "regime": "single_layer_isolated",
        "loss_terms": 4,
        "uses_full_backprop": False,
        "small": {"activation_overhead_mb": 290.0, "best_reward": 0.1389},
        "honest_status": (
            "reward-sparse below competence: code 0-2/36 successes, bio 1-5/36; "
            "held-out metrics stay flat. Memory-safe negative result."
        ),
    },
    "zero_backprop_rl": {
        "regime": "no_grad",
        "loss_terms": 1,
        "uses_full_backprop": False,
        "small": {"activation_overhead_mb": 292.0, "best_reward": 0.1389},
        "honest_status": "matches the GRPO skip/update pattern with no backward pass.",
    },
}


def target_layers_for(scale: str, stage: str) -> List[int]:
    """Return the frozen cartography target layers for `(scale, stage)`."""
    if scale not in TARGET_LAYERS:
        raise ValueError(f"unknown scale {scale!r}; expected one of {sorted(TARGET_LAYERS)}")
    if stage not in TARGET_LAYERS[scale]:
        raise ValueError(f"unknown stage {stage!r}; expected one of {sorted(TARGET_LAYERS[scale])}")
    return list(TARGET_LAYERS[scale][stage])


def universal_o1_sft(
    model,
    tokenizer,
    spec,
    doc_text: str,
    cal_texts: List[str],
    device: str,
    steps_per_layer: Optional[int] = None,
    save_sft_cache: bool = False,
    target_layers: Optional[List[int]] = None,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
) -> Tuple[object, Dict[str, object]]:
    """Universal 4-term O(1) SFT (self-extraction + null-space LoRA)."""
    return synthesize_universal_o1_sft(
        model,
        tokenizer,
        spec,
        doc_text,
        cal_texts,
        target_layers or target_layers_for(spec.scale, "sft"),
        device,
        mock_module_name=mock_module_name, mock_module_source=mock_module_source,
        r=LORA_RANK,
        steps_per_layer=steps_per_layer,
        save_sft_cache=save_sft_cache,
    )


def universal_zero_backprop_sft(
    model,
    tokenizer,
    spec,
    doc_text: str,
    cal_texts: List[str],
    device: str,
    target_layers: Optional[List[int]] = None,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
) -> Tuple[object, Dict[str, object]]:
    """1-term 0-backprop Ridge SFT (pure `no_grad`, negative control)."""
    return synthesize_zero_backprop_ridge_sft(
        model,
        tokenizer,
        spec,
        doc_text,
        cal_texts,
        target_layers or target_layers_for(spec.scale, "sft"),
        device,
        mock_module_name=mock_module_name, mock_module_source=mock_module_source,
        r=LORA_RANK,
    )


def universal_o1_dpo(
    model,
    tokenizer,
    spec,
    pref_pairs: List[Dict[str, str]],
    cal_texts: List[str],
    device: str,
    existing_mgr=None,
    target_layers: Optional[List[int]] = None,
) -> Tuple[object, Dict[str, object]]:
    """4-term Cached-Ref O(1) ResSkip DPO (single-layer isolated)."""
    return synthesize_o1_resskip_dpo(
        model,
        tokenizer,
        spec,
        pref_pairs,
        cal_texts,
        target_layers or target_layers_for(spec.scale, "dpo"),
        device,
        r=LORA_RANK,
        existing_mgr=existing_mgr,
    )


def universal_zero_backprop_dpo(
    model,
    tokenizer,
    spec,
    pref_pairs: List[Dict[str, str]],
    cal_texts: List[str],
    device: str,
    existing_mgr=None,
    target_layers: Optional[List[int]] = None,
) -> Tuple[object, Dict[str, object]]:
    """2-term 0-backprop contrastive preference Ridge DPO."""
    return synthesize_zero_backprop_contrastive_dpo(
        model,
        tokenizer,
        spec,
        pref_pairs,
        cal_texts,
        target_layers or target_layers_for(spec.scale, "dpo"),
        device,
        r=LORA_RANK,
        existing_mgr=existing_mgr,
    )


def universal_o1_grpo(
    model,
    tokenizer,
    spec,
    rl_tasks: List[Dict[str, object]],
    cal_texts: List[str],
    device: str,
    existing_mgr=None,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    seed: int = 42,
    precomputed_rollouts=None,
    target_layers: Optional[List[int]] = None,
) -> Tuple[object, Dict[str, object]]:
    """4-term single-layer detached GRPO with cached-reference KL."""
    return synthesize_o1_detached_grpo(
        model,
        tokenizer,
        spec,
        rl_tasks,
        cal_texts,
        target_layers or target_layers_for(spec.scale, "rl"),
        device,
        mock_module_name=mock_module_name,
        mock_module_source=mock_module_source,
        r=LORA_RANK,
        existing_mgr=existing_mgr,
        seed=seed,
        precomputed_rollouts=precomputed_rollouts,
    )


def universal_zero_backprop_rl(
    model,
    tokenizer,
    spec,
    rl_tasks: List[Dict[str, object]],
    cal_texts: List[str],
    device: str,
    existing_mgr=None,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    seed: int = 42,
    precomputed_rollouts=None,
    target_layers: Optional[List[int]] = None,
) -> Tuple[object, Dict[str, object]]:
    """1-term 0-backprop advantage-weighted Ridge RL."""
    return synthesize_zero_backprop_adv_ridge_rl(
        model,
        tokenizer,
        spec,
        rl_tasks,
        cal_texts,
        target_layers or target_layers_for(spec.scale, "rl"),
        device,
        mock_module_name=mock_module_name,
        mock_module_source=mock_module_source,
        r=LORA_RANK,
        existing_mgr=existing_mgr,
        seed=seed,
        precomputed_rollouts=precomputed_rollouts,
    )


__all__ = [
    "BLOCK_SPECS",
    "LORA_RANK",
    "TARGET_LAYERS",
    "target_layers_for",
    "universal_o1_dpo",
    "universal_o1_grpo",
    "universal_o1_sft",
    "universal_zero_backprop_dpo",
    "universal_zero_backprop_rl",
    "universal_zero_backprop_sft",
]
