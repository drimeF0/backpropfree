"""Run independent Kaggle sprints and refresh the notebook after each stage."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from breadth_lab.report import LAB, LOG, WORK, refresh


SESSION_START = 1796208412  # Jupyter session started 2026-12-02 10:46:52 UTC
TOURNAMENT_START = SESSION_START + int(9.5 * 3600)
CONCEALED_START = SESSION_START + 10 * 3600
SESSION_END = SESSION_START + 12 * 3600
SPRINT_SECONDS = 75 * 60


def run_job(name, entry, arguments, gpus, budget=SPRINT_SECONDS):
    print("Starting", name, "on", gpus, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, PYTHONPATH=str(LAB),
               HF_HOME="/tmp/breadth_hf", HF_HUB_DISABLE_PROGRESS_BARS="1",
               OMP_NUM_THREADS="3", PYTHONUNBUFFERED="1")
    began = time.monotonic()
    with (WORK / (name + ".log")).open("a") as log:
        job = subprocess.Popen([sys.executable, str(LAB / entry), *map(str, arguments)], cwd=LAB,
                               env=env, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
        (WORK / (name + ".pid")).write_text(str(job.pid))
        try:
            code = job.wait(timeout=max(1, budget))
            status = "ok" if code == 0 else "failed"
        except subprocess.TimeoutExpired:
            os.killpg(job.pid, signal.SIGTERM)
            try:
                job.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(job.pid, signal.SIGKILL)
                job.wait()
            status = "timeout"
    event = {"iteration": 0, "paradigm": name, "status": status, "run_wall_sec": round(time.monotonic() - began, 2),
             "gpus": gpus, "full_backprop": False}
    with LOG.open("a") as out:
        out.write(json.dumps(event) + "\n")
    print(event, flush=True)
    return status == "ok"


def sprint(method, setup="8bit", gpus="0", phase="diagnostic", seed=42, kl=8, budget=SPRINT_SECONDS):
    domains = ["code_api", "bio_logic"]
    if phase == "tournament":
        domains.append("pop_culture")
    args = [method, "--setup", setup, "--phase", phase, "--seed", seed, "--kl", kl, "--domains", *domains]
    if method in (1, 3) and setup == "8bit" and gpus == "0,1":
        args.append("--dual")
    name = f"{phase}_{method}_{setup}_{seed}"
    return run_job(name, "breadth_lab/run.py", args, gpus, budget)


def alive(pid):
    path = Path(f"/proc/{pid}/stat")
    try:
        return path.read_text().split(") ", 1)[1][0] != "Z"
    except FileNotFoundError:
        return False


def await_processes(jobs, budget=SPRINT_SECONDS):
    pids = [int((WORK / (name + ".pid")).read_text()) for name in jobs]
    deadline = time.monotonic() + budget
    while any(alive(pid) for pid in pids):
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Active setup processes exceeded the allotted time: {jobs}")
        time.sleep(15)


def diagnostics(resume_mezo=False):
    if resume_mezo:
        refresh("Subspace MeZO is running on two independent int8 Ornith replicas.")
        await_processes(("diagnostic_1_8bit_42",))
        run_job("precision_sanity_retry", "breadth_lab/precision.py", [], "0,1", 900)
        refresh("The matched int8 and FP16 precision probe exited.")
    else:
        refresh("Iteration 0 audited. Base Ornith and associative memory runs are in progress.")
        await_processes(("base9b", "sprint4"))
        refresh("Base Ornith and the associative memory sprint exited.")
        run_job("precision_sanity", "breadth_lab/precision.py", [], "0,1", 900)
        refresh("The matched int8 and FP16 precision probe exited.")
        sprint(1, gpus="0,1")
    refresh("Subspace MeZO sprint exited.")
    with ThreadPoolExecutor(max_workers=2) as pool:
        micro = pool.submit(sprint, 2)
        meta = pool.submit(sprint, 5, gpus="1")
        micro.result()
        meta.result()
    refresh("Micro-LoRA and Doc-to-LoRA sprints exited.")
    sprint(3, gpus="0,1")
    refresh("Spectral NES sprint exited.")
    beginning = time.monotonic()
    run_job("fp16_diagnostic_base", "breadth_lab/baseline.py", ["fp16"], "0,1", 1800)
    sprint(6, "8bit", budget=min(1800, SPRINT_SECONDS - (time.monotonic() - beginning)))
    sprint(6, "fp16", "0,1", budget=SPRINT_SECONDS - (time.monotonic() - beginning))
    refresh("Diagnostic sprints exited. Rankings use completed cells and matched controls.")


if __name__ == "__main__":
    diagnostics(resume_mezo="--resume-mezo" in sys.argv[1:])
