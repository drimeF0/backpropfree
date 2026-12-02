"""Run the unedited control through the same evaluator as the candidates."""
import argparse
import time

import torch

from breadth_lab.common import DOMAINS, assigned_gpus, audit, benchmark, evaluate_cell, load_calibration, load_model, log_record, peaks, reset_peaks, setup_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", choices=("small", "8bit", "fp16", "audit"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS[:2])
    parser.add_argument("--kl", type=int, default=8)
    args = parser.parse_args()
    if args.setup == "audit":
        audit()
        return
    setup_evaluation(args.setup)
    model, tokenizer, spec = load_model(args.setup)
    _, kl = load_calibration(tokenizer, args.setup, args.kl)
    for domain in args.domains:
        start = time.monotonic()
        reset_peaks()
        batch = benchmark.get_domain_batch(domain, args.seed)
        scores = evaluate_cell(model, tokenizer, spec, domain, args.seed, batch, kl, None)
        log_record({"iteration": 0, "paradigm": "base", "status": "measured",
                    "domain": domain, "seed": args.seed, "setup": args.setup, "kl_n": len(kl),
                    "wall_sec": round(time.monotonic() - start, 2), "peak_mib": peaks(),
                    "full_backprop": False, "gpus": assigned_gpus(), **scores})


if __name__ == "__main__":
    torch.manual_seed(42)
    main()
