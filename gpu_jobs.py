"""All GPU runs in one process, so one SIGTERM stops everything and the same command carries on.
gpu train <minutes> <name> -- .venv/bin/python gpu_jobs.py speed|train|auto --allow-gpu   (absolute paths for both)

speed: a few minutes per model; writes results/speed.json with memory, speed and the time the full plan needs.
train: for each task, settings are compared on validation, then the best is repeated with two more seeds.
auto:  speed, a line in the STATUS file, then train if the full plan takes under 15 hours.
Test-set predictions are written for every run, but choices use validation log loss only."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import train as T

QWEN, S360, S135 = "Qwen/Qwen3-0.6B-Base", "HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-135M"
REV = {QWEN: "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", S360: "f8027fd0eaeea54caa13c31d31b9fdc459c38b49", S135: "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"}
SETS = {"headline": ["val", "test"], "dialect": ["val", "test", "news", "besstie"]}
EPOCHS = {"headline": 2, "dialect": 3}
# name -> (model, extra arguments). The other models use the setting that wins on Qwen.
SETTINGS = {
    "headline": {"hard": ["--lr", "1e-4"], "soft": ["--lr", "1e-4", "--soft-targets"], "soft-lr3": ["--lr", "3e-4", "--soft-targets"]},
    "dialect": {"lr1": ["--lr", "1e-4"], "lr3": ["--lr", "3e-4"], "lr1-r64": ["--lr", "1e-4", "--rank", "64"]},
}
RUNS = Path("runs/gpu")
STATUS = Path.home() / "portfolio/agents/small-models/STATUS"


def go(task, name, model, extra, a, *more):
    out = RUNS / f"{task}-{name}"
    done = out / "summary.json"
    if not done.exists():
        print(f"=== {time.strftime('%F %T')} {out.name}", flush=True)
        argv = [task, "--model", model, "--revision", REV[model], "--out", str(out), "--epochs", str(EPOCHS[task]), "--eval-every", "300",
                "--save-every", "200", "--max-tokens", "4000", *extra, *more] + (["--allow-gpu"] if a.allow_gpu else [])
        code = T.main(argv)
        gc.collect()
        T.torch.cuda.empty_cache()
        if code or T.STOP:
            print("stopped; the same command carries on", flush=True)
            sys.exit(0)
    return json.loads(done.read_text())


def speed(a):
    """120 steps each, from which the length of the full plan follows."""
    res, seconds = {}, 0.0
    for task in SETS:
        for model in [QWEN, S360, S135]:
            s = go(task, f"speed-{model.split('/')[1]}", model, ["--lr", "1e-4"], a, "--steps", "120", "--eval-every", "120")
            n = {"headline": 55422, "dialect": 72241}[task]
            full = s["seconds_per_step"] * n / 32 * EPOCHS[task] * 1.1 + 60  # evaluation, loading and predictions
            repeats = {QWEN: 5, S360: 3, S135: 1}[model]
            seconds += full * repeats
            res[f"{task} {model}"] = {"seconds_per_step": s["seconds_per_step"], "peak_gpu_gb": round(s["peak_gpu_gb"] or 0, 2),
                                      "minutes_per_full_run": round(full / 60, 1), "planned_runs": repeats, "val_after_120_steps": s["log"][-1]}
    res["full_plan_hours"] = round(seconds / 3600, 2)
    Path("results/speed.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)
    return res


def auto(a):
    r = speed(a)
    q = r[f"dialect {QWEN}"]
    with open(STATUS, "a") as f:
        f.write(f"{time.strftime('%FT%T%z')} GPU speed test: {q['seconds_per_step']} s/step and {q['peak_gpu_gb']} GB for the largest job "
                f"(Qwen3-0.6B, dialect); full plan about {r['full_plan_hours']} hours\n")
        if r["full_plan_hours"] >= 15:
            f.write("QUESTION: the full training plan is over 15 hours. Suggested: drop the repeat seeds, which more than halves it\n")
    if r["full_plan_hours"] < 15:
        full(a)


def full(a):
    for task, sets in SETS.items():
        more = ["--predict", *sets]
        tried = {k: go(task, f"qwen-{k}", QWEN, x, a, *more) for k, x in SETTINGS[task].items()}
        best = min(tried, key=lambda k: tried[k]["best"]["log_loss"])
        x = SETTINGS[task][best]
        print(f"{task}: best setting on validation: {best}", flush=True)
        go(task, f"smol360-{best}", S360, x, a, *more)
        go(task, f"smol135-{best}", S135, x, a, *more)
        for seed in "12":
            go(task, f"qwen-{best}-seed{seed}", QWEN, x, a, "--seed", seed, *more)
            go(task, f"smol360-{best}-seed{seed}", S360, x, a, "--seed", seed, *more)
    print("ALL RUNS DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["speed", "train", "auto"])
    ap.add_argument("--allow-gpu", action="store_true")
    a = ap.parse_args()
    T.install_stop()
    {"speed": speed, "train": full, "auto": auto}[a.stage](a)
