"""Evaluate the diagnostic leaders and freeze one recipe for concealed evaluation."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time

from breadth_lab.pipeline import (
    CONCEALED_START, SESSION_END, TOURNAMENT_START,
    await_processes, run_job, sprint,
)
from breadth_lab.report import LAB, WORK, rank, records, refresh

DOMAIN_NAMES = ["code_api", "bio_logic", "pop_culture"]
FROZEN = WORK / "breadth_freeze.json"


def source_hashes():
    paths = [
        "breadth_lab/adapters.py", "breadth_lab/common.py", "breadth_lab/methods.py",
        "breadth_lab/run.py", "breadth_lab/final_breadth.py", "breadth_lab/tournament.py",
        "run_final_verification.py", "universal_eval.py", "universal_benchmark.py",
        "universal_sandbox.py", "skill_cartography.json",
    ]
    return {name: hashlib.sha256((LAB / name).read_bytes()).hexdigest() for name in paths}


def pause_until(epoch):
    while time.time() < epoch:
        time.sleep(min(30, epoch - time.time()))


def time_for_job():
    # Reserve the last 25 minutes for the single concealed verification.
    return max(0, min(75 * 60, SESSION_END - 25 * 60 - time.time()))


def control_exists(setup, seed, kl):
    return {r.get("domain") for r in records() if r.get("paradigm") == "base"
            and r.get("setup") == setup and r.get("seed") == seed and r.get("kl_n") == kl
            and r.get("status") == "measured"} == set(DOMAIN_NAMES)


def controls(setup, gpus, kl):
    for seed in (42, 1337):
        if not control_exists(setup, seed, kl) and time_for_job() > 0:
            run_job(f"tournament_control_{setup}_{seed}", "breadth_lab/baseline.py",
                    [setup, "--seed", seed, "--kl", kl, "--domains", *DOMAIN_NAMES], gpus, time_for_job())


def run_candidate(method, setup, gpus, kl):
    for seed in (42, 1337):
        if time_for_job() <= 0:
            break
        sprint(method, setup, gpus, "tournament", seed, kl, time_for_job())


def promoted(method):
    template = (
        '"""Frozen breadth tournament winner. Use with a frozen backbone and source document."""\n\n'
        "from functools import partial\n"
        "from breadth_lab.run import prepare, synthesize\n\n"
        f"METHOD = {method}\n"
        "prepare_winner = partial(prepare, METHOD)\n"
        "synthesize_winner = partial(synthesize, METHOD)\n"
    )
    (LAB / "blocks_library" / "breadth_winner.py").write_text(template, encoding="utf-8")


def main():
    await_processes(("breadth_diagnostics",), budget=9 * 3600)
    leaders = rank(records())[:2]
    if len(leaders) < 2:
        refresh("Tournament unavailable because fewer than two paradigms have matched diagnostic cells.")
        return
    refresh("Diagnostic ranking recorded. Tournament opens at hour 9.5.")
    pause_until(TOURNAMENT_START)
    methods = [row["method"] for row in leaders]
    kl = 64
    if all(method != 6 for method in methods):
        with ThreadPoolExecutor(max_workers=2) as pool:
            ctl42 = pool.submit(run_job, "tournament_control_8bit_42", "breadth_lab/baseline.py",
                                ["8bit", "--seed", 42, "--kl", kl, "--domains", *DOMAIN_NAMES], "0", time_for_job())
            ctl1337 = pool.submit(run_job, "tournament_control_8bit_1337", "breadth_lab/baseline.py",
                                  ["8bit", "--seed", 1337, "--kl", kl, "--domains", *DOMAIN_NAMES], "1", time_for_job())
            ctl42.result()
            ctl1337.result()
            first = pool.submit(run_candidate, methods[0], "8bit", "0", kl)
            second = pool.submit(run_candidate, methods[1], "8bit", "1", kl)
            first.result()
            second.result()
    else:
        for method in methods:
            setup, gpus = ("fp16", "0,1") if method == 6 else ("8bit", "0,1")
            controls(setup, gpus, kl)
            run_candidate(method, setup, gpus, kl)
    refresh("The full-suite tournament has exited.")
    standings = rank(records(), "tournament")
    if len(standings) < 2:
        refresh("Tournament incomplete. The concealed suite remains untouched.")
        return
    winner = standings[0]
    method = winner["method"]
    setup = "fp16" if method == 6 else "8bit"
    freeze = {"method": method, "setup": setup, "standings": standings, "kl_n": kl,
              "not_before": CONCEALED_START, "deadline": SESSION_END,
              "source_hashes": source_hashes(),
              "training_policy": "source RL transfer" if method == 3 else "document only"}
    with FROZEN.open("x", encoding="utf-8") as f:
        json.dump(freeze, f, indent=2)
    pause_until(CONCEALED_START)
    if time.time() >= SESSION_END:
        refresh("The session budget expired before concealed verification.")
        return
    def concealed():
        return run_job("breadth_final", "run_final_verification.py", ["--breadth-freeze", FROZEN],
                       "0,1" if setup == "fp16" else "0", SESSION_END - time.time())

    def transfers():
        for result in standings[:2]:
            budget = min(1200, SESSION_END - time.time())
            if budget <= 0:
                break
            sprint(result["method"], "small", "1", "transfer", 42, 8, budget)

    if setup == "fp16":
        ok = concealed()
        transfers()
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            final = pool.submit(concealed)
            transfer = pool.submit(transfers)
            ok = final.result()
            transfer.result()
    if ok and winner["primary_delta"] > 0 and winner["utility"] > 0:
        promoted(method)
    if ok:
        refresh("The frozen winner completed concealed verification.")
    else:
        refresh("The concealed verification job failed. The single-use marker prevents a second attempt.")


if __name__ == "__main__":
    main()
