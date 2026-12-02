"""Single-entry concealed run for a frozen research recipe."""

import json
from pathlib import Path
import time

import torch

from breadth_lab.common import (
    WORK, benchmark, evaluate, load_calibration, load_model, log_record,
    peaks, reset_peaks, setup_evaluation,
)
from breadth_lab.run import prepare, synthesize
from breadth_lab.tournament import CONCEALED_START, FROZEN, SESSION_END, source_hashes
from guards import NoBackpropGuard


@torch.no_grad()
def run(freeze_path, evaluate_heldout):
    if Path(freeze_path).resolve() != FROZEN:
        raise ValueError("Expected the frozen tournament manifest")
    manifest = json.loads(FROZEN.read_text())
    if not CONCEALED_START <= time.time() < SESSION_END:
        raise RuntimeError("Concealed verification is outside the final window")
    if (manifest["not_before"] != CONCEALED_START or manifest["deadline"] != SESSION_END
            or manifest["source_hashes"] != source_hashes()):
        raise RuntimeError("The frozen manifest and source files disagree")
    marker = WORK / "concealed_opened.json"
    if marker.exists():
        raise RuntimeError("The concealed suite has already been opened")
    start = time.monotonic()
    method, setup = manifest["method"], manifest["setup"]
    setup_evaluation(setup)
    model, tok, spec = load_model(setup)
    calibration, kl_texts = load_calibration(tok, setup, manifest["kl_n"])
    prepared = prepare(method, model, tok, spec, calibration)
    reset_peaks()
    torch.manual_seed(42)

    if time.time() >= SESSION_END:
        raise RuntimeError("The final window expired while preparing the model")

    # Creating the marker and opening the suite happen together after the model is ready.
    with marker.open("x", encoding="utf-8") as f:
        json.dump({"opened_at": time.time(), "method": method, "source_hashes": manifest["source_hashes"]}, f)
    heldout = benchmark.get_concealed_heldout_suite()
    base = evaluate_heldout(model, tok, spec, heldout, "cuda:0")
    if method == 3:
        training = benchmark.get_domain_batch("code_api", seed=42)
    else:
        training = {key: heldout[key] for key in ("doc_text", "mock_module_name", "mock_module_source")}
        training["pref_train"] = []
    with NoBackpropGuard(model, regime="no_grad") as guard:
        manager, synthesis = synthesize(method, model, tok, spec, training, calibration, 42, None, prepared, setup)
        guard.assert_backbone_no_grad()
    try:
        edited = evaluate_heldout(model, tok, spec, heldout, "cuda:0")
        retention = evaluate.evaluate_shared_retention(
            model, tok, spec, kl_texts, "cuda:0", lora_manager=manager
        )
        log_record({"iteration": method, "paradigm": "concealed", "setup": setup,
                    "status": "measured", "training_policy": manifest["training_policy"],
                    "base": base, "heldout": edited, "retention": retention, "synthesis": synthesis,
                    "peak_mib": peaks(), "wall_sec": time.monotonic() - start, "full_backprop": False})
    finally:
        manager.uninstall()
