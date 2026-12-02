"""Measure one paradigm using disjoint training and benchmark data."""
import argparse
from contextlib import ExitStack
import json
import time
import traceback

import torch

from breadth_lab.common import (
    DOMAINS, LAB, assigned_gpus, benchmark, evaluate_cell, load_calibration, load_model,
    log_record, peaks, reset_peaks, setup_evaluation, training_items,
)
from guards import NoBackpropGuard, cleanup_cuda
from breadth_lab.methods import (
    NAMES, associative_memory, context_ridge, doc_to_lora, mezo, micro_bank,
    spectral_nes, train_meta_projector,
)


def targets(spec):
    atlas = json.loads((LAB / "skill_cartography.json").read_text())
    layers = atlas[spec.scale]["capability_map"]["recommended_targets"]["sft_layers"]
    return [i for i in layers if spec.layer_types[i] == "full_attention"]


def prepare(method, model, tokenizer, spec, calibration):
    if method != 5:
        return None
    start = time.monotonic()
    devices = list(range(torch.cuda.device_count()))
    with torch.random.fork_rng(devices=devices), NoBackpropGuard(model, regime="no_grad"):
        torch.manual_seed(42)
        projector = train_meta_projector(model, tokenizer, calibration, targets(spec)[-2])
    return projector, time.monotonic() - start


def synthesize(method, model, tokenizer, spec, batch, calibration, seed, replica, prepared, setup):
    layers = targets(spec)
    layer = layers[-2]
    if method in (1, 2, 3, 6):
        items = training_items(model, tokenizer, spec, batch, "8bit" if setup == "fp16" else setup)
    if method == 1:
        return mezo(model, tokenizer, spec, batch, items, layers, seed, replica)
    if method == 2:
        return micro_bank(model, tokenizer, batch, items, layer, calibration)
    if method == 3:
        return spectral_nes(model, tokenizer, batch, items, layer, calibration, seed, replica)
    if method == 4:
        return associative_memory(model, tokenizer, batch, layer, calibration)
    if method == 5:
        manager, details = doc_to_lora(model, tokenizer, batch, layer, prepared[0])
        return manager, {**details, "meta_train_sec": prepared[1]}
    if method == 6:
        return context_ridge(model, tokenizer, batch, items, layers[-1])
    raise ValueError(method)


def run_case(args, model, tok, spec, domain, calibration, kl, replica, prepared):
    torch.manual_seed(args.seed)
    batch = benchmark.get_domain_batch(domain, args.seed)
    identification = {"iteration": args.method, "paradigm": NAMES[args.method],
                      "setup": args.setup, "seed": args.seed, "phase": args.phase,
                      "domain": domain, "full_backprop": False, "gpus": assigned_gpus()}
    start = time.monotonic()
    manager = None
    reset_peaks()
    print("START", identification, flush=True)
    try:
        with ExitStack() as stack:
            if replica is not None:
                stack.enter_context(NoBackpropGuard(replica, regime="no_grad"))
            guard = stack.enter_context(NoBackpropGuard(model, regime="no_grad"))
            manager, diag = synthesize(
                args.method, model, tok, spec, batch, calibration, args.seed,
                replica, prepared, args.setup
            )
            guard.assert_backbone_no_grad()
            if diag["loss_terms"] > 4:
                raise RuntimeError("Loss term budget exceeded")
            synth_peak = peaks()
        scores = evaluate_cell(model, tok, spec, domain, args.seed, batch, kl, manager)
        if hasattr(manager, "hits"):
            diag.update(router_hits=manager.hits, router_examples=manager.seen)
        log_record({
            **identification, "status": "measured",
            "synthesis": {**diag, "wall_sec": round(guard.metrics.wall_time_sec, 2),
                          "peak_mib": synth_peak},
            "kl_n": len(kl), "peak_mib": peaks(),
            "wall_sec": round(time.monotonic() - start, 2),
            "anti_cheat": {"regex_document_extraction": False, "manual_anchors": False,
                           "zero_autograd": guard.metrics.backbone_grad_disabled_verified},
            **scores,
        })
        return True
    except Exception as exc:
        traceback.print_exc()
        log_record({**identification, "status": "failed", "error": str(exc), "peak_mib": peaks(),
                    "wall_sec": round(time.monotonic() - start, 2)})
        return False
    finally:
        if manager is not None:
            manager.uninstall()
        cleanup_cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", type=int, choices=NAMES)
    parser.add_argument("--setup", choices=("8bit", "fp16", "small"), default="8bit")
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS[:2])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kl", type=int, default=8)
    parser.add_argument("--phase", choices=("diagnostic", "tournament", "transfer"), default="diagnostic")
    parser.add_argument("--dual", action="store_true")
    args = parser.parse_args()
    setup_evaluation(args.setup)
    model, tok, spec = load_model(args.setup)
    replica = None
    if args.dual and args.setup == "8bit" and args.method in (1, 3):
        replica, _, _ = load_model("8bit", gpu=1)
    calibration, kl = load_calibration(tok, args.setup, args.kl)
    prepared = prepare(args.method, model, tok, spec, calibration)
    results = [run_case(args, model, tok, spec, domain, calibration, kl, replica, prepared)
               for domain in args.domains]
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
