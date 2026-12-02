"""Build the breadth notebook from the append-only experiment records."""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean

LAB = Path(__file__).resolve().parent.parent
WORK = LAB / "breadth_lab"
LOG = LAB / "experiments_breadth.jsonl"
NOTEBOOK = LAB / "lab_notebook_breadth.md"
LABELS = {
    1: ("Subspace MeZO", "Paired forward finite differences over fixed rank-4 attention factors"),
    2: ("Micro-LoRA bank", "Section-specific rank-2 edits with a calibrated top-1 cosine gate"),
    3: ("Spectral NES", "Evolution strategies on spectral coefficients with executable reward and KL"),
    4: ("Associative memory", "Compressed document states injected through gated cross-attention"),
    5: ("Doc-to-LoRA", "Generic meta-training and one document-encoder pass per compilation"),
    6: ("Context ridge", "Low-rank context distillation with a matched FP16 and int8 comparison"),
}
METRIC = {"code_api": "code_pass1", "bio_logic": "logic_1turn_acc", "pop_culture": "para_acc"}


def records():
    result = []
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return result


def rank(data, phase="diagnostic"):
    cells = defaultdict(dict)
    control = {}
    for item in data:
        if item["status"] != "measured" or "domain_eval" not in item:
            continue
        domain = item["domain"]
        key = (item["setup"], item["seed"], domain, item["kl_n"])
        if item["iteration"] == 0:
            control[key] = item
        elif item.get("phase") == phase and item["setup"] != "small":
            if item["iteration"] != 6 or item["setup"] == "fp16":
                cells[item["iteration"]][key] = item
    domains = {"code_api", "bio_logic"} if phase == "diagnostic" else set(METRIC)
    seeds = {42} if phase == "diagnostic" else {42, 1337}
    ranked = []
    for method, run in cells.items():
        if {(key[1], key[2]) for key in run} != {(s, d) for s in seeds for d in domains}:
            continue
        deltas = []
        for key, item in run.items():
            if key not in control:
                break
            baseline = control[key]
            d = item["domain"]
            r, ref = item["retention"], baseline["retention"]
            ed, bd = item["domain_eval"], baseline["domain_eval"]
            pref = item.get("preference", {})
            dp = pref.get("dpo_win_rate", 0) - baseline.get("preference", {}).get("dpo_win_rate", 0)
            delta = ed[METRIC[d]] - bd[METRIC[d]]
            # Interpret retention and overfitting as costs of the observed primary gain.
            score = (delta + 0.25 * dp + 0.25 * (r["real_anchors_acc"] - ref["real_anchors_acc"])
                     - 0.25 * max(0, 1 - r["retention_acc"]) - 0.25 * ed.get("sibling_bleed", 0)
                     - 0.10 * r["kl_div"])
            deltas.append((delta, score))
        else:
            ranked.append({"method": method, "utility": mean(x[1] for x in deltas),
                           "primary_delta": mean(x[0] for x in deltas)})
    return sorted(ranked, key=lambda item: (-item["utility"], -item["primary_delta"], item["method"]))


def format_cell(item, key):
    value = item.get("domain_eval", {}).get(key)
    return str(value) if value is not None else "—"


def refresh(state):
    data = records()
    measured = [r for r in data if r.get("domain_eval") and r["status"] == "measured"]
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Breadth research notebook", "",
        f"Updated {updated}. {state}", "",
        "Repo baseline at `5c20c2b`. Kaggle has two Tesla T4 GPUs with 15,360 MiB each.",
        "The benchmark integrity check verified oracle execution and the recorded split checks.",
        "Training uses source documents, generated examples, generic calibration, or the designated DPO/RL training split.",
        "The diagnostic uses seed 42 and the code API and fictional-biography logic tracks. The tournament uses both seeds and all three tracks.",
        "Code scores come from the original 2-second sandbox. Greedy evaluation uses a common batch cap of four. KL uses matched token chunks of 64.",
        "The measured precision is FP16 for activations. The small ridge systems are solved on CPU because the installed CUDA build lacks the T4 solve kernel.",
        "Ranking uses the mean matched primary gain. It adds one quarter of the changes in raw DPO wins and real-anchor accuracy, then deducts one quarter of the retention shortfall and bleed and one tenth of KL.",
        "", "## Paradigm tradeoff matrix", "",
        "| # | Paradigm | Mechanism | Code Pass@1 | Bio Logic | DPO wins (code / bio) | Real anchors (code / bio) | Maximum KL | Min. retention | Peak MiB |",
        "|---|---|---|---:|---:|---|---|---:|---:|---|",
    ]
    for method, (label, explanation) in LABELS.items():
        setup = "fp16" if method == 6 else "8bit"
        cells = {r["domain"]: r for r in measured if r["iteration"] == method
                 and r["phase"] == "diagnostic" and r["setup"] == setup}
        code, bio = (cells.get(d, {}) for d in ("code_api", "bio_logic"))
        code_val, bio_val = format_cell(code, "code_pass1"), format_cell(bio, "logic_1turn_acc")
        dpo = " / ".join(str(c.get("preference", {}).get("dpo_win_rate", "—")) for c in (code, bio))
        anchors = " / ".join(str(c.get("retention", {}).get("real_anchors_acc", "—")) for c in (code, bio))
        kl = max((c["retention"]["kl_div"] for c in cells.values()), default="—")
        retention = min((c["retention"]["retention_acc"] for c in cells.values()), default="—")
        peak = [str(max(row)) for row in zip(*(c["peak_mib"] for c in cells.values()))] if cells else []
        lines.append(f"| {method} | {label} | {explanation} | {code_val} | {bio_val} | {dpo} | {anchors} | {kl} | {retention} | {' / '.join(peak) or '—'} |")
    lines.extend(["", "## Diagnostic observations", ""])
    for method in LABELS:
        cells = [r for r in measured if r["iteration"] == method and r.get("phase") == "diagnostic"]
        for row in cells:
            synth = row["synthesis"]
            match = next((r for r in measured if r["paradigm"] == "base"
                          and r["setup"] == row["setup"] and r["domain"] == row["domain"]
                          and r["seed"] == row["seed"]), None)
            metric = METRIC[row["domain"]]
            primary = row["domain_eval"][metric]
            delta = f", change {primary - match['domain_eval'][metric]:+.4f}" if match else ""
            lines.append(f"- {LABELS[method][0]}, {row['setup']} {row['domain']}. Primary {primary:.4f}{delta}. Synthesis {synth['wall_sec']:.2f} s.")
            if "router_hits" in synth:
                lines.append(f"  The gate activated on {synth['router_hits']}/{synth['router_examples']} routed examples.")
            if "train_reward_selected" in synth:
                lines.append(f"  Training reward moved from {synth['train_reward_base']:.3f} to {synth['train_reward_selected']:.3f}.")
            if "compile_sec" in synth:
                lines.append(f"  One document compilation took {synth['compile_sec']:.3f} s.")
    lines.extend(["", "## Measured cells", "",
                  "| Phase | Method | Setup | Seed | Domain | Primary | Sibling bleed | DPO win | Real anchors | KL | Retention | Wall sec |",
                  "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in measured:
        d = row["domain"]
        r = row["retention"]
        lines.append(f"| {row.get('phase', 'control')} | {row['paradigm']} | {row['setup']} | {row['seed']} | {d} | "
                     f"{format_cell(row, METRIC[d])} | {format_cell(row, 'sibling_bleed')} | "
                     f"{row.get('preference', {}).get('dpo_win_rate', '—')} | {r['real_anchors_acc']} | "
                     f"{r['kl_div']} | {r['retention_acc']} | {row['wall_sec']} |")
    notes = [r for r in data if r["status"] in ("failed", "timeout") or r["paradigm"] in ("precision_sanity", "concealed")]
    if notes:
        lines.extend(["", "## Run notes", ""])
        for row in notes:
            lines.append(f"- `{json.dumps(row, sort_keys=True)}`")
    for phase in ("diagnostic", "tournament"):
        standings = rank(data, phase)
        if standings:
            lines.extend(["", f"## {phase.capitalize()} ranking", ""])
        for i, row in enumerate(standings, 1):
            lines.append(f"{i}. {LABELS[row['method']][0]}, utility {row['utility']:+.4f}, primary delta {row['primary_delta']:+.4f}.")
    temp = NOTEBOOK.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(NOTEBOOK)


if __name__ == "__main__":
    import sys
    refresh(" ".join(sys.argv[1:]) or "Measured research results.")
