"""Phase 1/2 Reference Baselines: Base_Unedited & InContext_Oracle on Qwen4-35B-A3B-Uncensored."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from guards_qwen4 import NoBackpropGuard, measure_static_vram_mb
from qwen4_eval_utils import (
    evaluate_domain,
    evaluate_shared_retention,
    get_domain_batch,
    load_smoltalk_disjoint_qwen4,
    log_experiment_jsonl,
)
from qwen4_gguf_loader import load_qwen4_gguf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["bio_logic", "pop_culture", "code_api"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model, tok, meta = load_qwen4_gguf(device_mode="auto")
    static_mb = measure_static_vram_mb(model)
    _, kl_texts = load_smoltalk_disjoint_qwen4(tok)

    rows = []
    with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb):
        ret_base = evaluate_shared_retention(model, tok, kl_texts, device="cuda:0", compute_kl=False)
        print("[Base Shared Retention]", ret_base, flush=True)

        for domain in args.domains:
            t0 = time.time()
            base_m = evaluate_domain(model, tok, domain, args.seed, device="cuda:0", prefix_doc=False)
            rec_b = {
                "phase": "baselines", "method": "Base_Unedited", "mode": meta["device_mode"],
                "domain": domain, "seed": args.seed, "domain_metrics": base_m,
                "retention_metrics": ret_base, "wall_sec": round(time.time() - t0, 2),
            }
            log_experiment_jsonl(rec_b)
            rows.append(rec_b)
            print(f"  [Base {domain}] {base_m}", flush=True)

            t1 = time.time()
            ora_m = evaluate_domain(model, tok, domain, args.seed, device="cuda:0", prefix_doc=True)
            rec_o = {
                "phase": "baselines", "method": "InContext_Oracle", "mode": meta["device_mode"],
                "domain": domain, "seed": args.seed, "domain_metrics": ora_m,
                "wall_sec": round(time.time() - t1, 2),
            }
            log_experiment_jsonl(rec_o)
            rows.append(rec_o)
            print(f"  [Oracle {domain}] {ora_m}", flush=True)

    out_path = LAB_DIR / f"baselines_summary_{meta['device_mode']}.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[baselines] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
