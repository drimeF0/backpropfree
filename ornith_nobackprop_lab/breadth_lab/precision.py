"""Match frozen FP16 and int8 logits before fitting the analytical adapter."""

import argparse
import gc
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from breadth_lab.common import load_calibration, load_model, log_record, peaks, reset_peaks
from unified_model_utils import get_lm_head, get_text_model


@torch.no_grad()
def sample(model, tokenizer, texts):
    head = get_lm_head(model)
    lm = get_text_model(model)
    values, targets = [], []
    for text in texts:
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=160).input_ids.to("cuda:0")
        hidden = lm(input_ids=ids, use_cache=False).last_hidden_state[0]
        positions = torch.linspace(0, len(hidden) - 2, steps=4, device=hidden.device).long()
        values.append(head(hidden[positions].to(head.weight.device)).float().log_softmax(-1).cpu())
        targets.append(ids[0, positions.to(ids.device) + 1].cpu())
    return torch.cat(values), torch.cat(targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", default="both", choices=("8bit", "fp16", "both"))
    args = parser.parse_args()
    saved = {}
    start = time.monotonic()
    file = Path("/tmp/breadth_8bit_probe.pt")
    for setup in (("8bit", "fp16") if args.setup == "both" else (args.setup,)):
        reset_peaks()
        model, tokenizer, _ = load_model(setup)
        calibration, _ = load_calibration(tokenizer, setup, 1)
        values, targets = sample(model, tokenizer, calibration[:8])
        saved[setup] = (values, targets, peaks())
        if setup == "8bit":
            torch.save(saved[setup], file)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    if "fp16" not in saved:
        return
    fp, target, fp_peak = saved["fp16"]
    quant, qt, int_peak = saved.get("8bit") or torch.load(file, weights_only=True)
    assert torch.equal(target, qt), "Expected identical tokenized inputs"
    log_record({"iteration": 0, "paradigm": "precision_sanity", "status": "measured",
                "positions": len(fp), "kl_fp16_to_int8": F.kl_div(
                    quant, fp, reduction="batchmean", log_target=True
                ).item(), "greedy_agreement": (fp.argmax(1) == quant.argmax(1)).float().mean().item(),
                "fp16_nll": F.nll_loss(fp, target).item(), "8bit_nll": F.nll_loss(quant, target).item(),
                "fp16_peak_mib": fp_peak, "8bit_peak_mib": int_peak,
                "wall_sec": time.monotonic() - start, "full_backprop": False})


if __name__ == "__main__":
    main()
