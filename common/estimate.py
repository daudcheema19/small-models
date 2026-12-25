"""Usage estimate for the full Opus run from the pilot, and token counts for the GPU plan.
Run: uv run python -m common.estimate    Writes results/estimate.json"""
import json
from pathlib import Path

import pandas as pd

from common.opus import cost

TUNE = {"headline": 300, "dialect": 300}  # as estimated before the run; it was then split into three prompts of 200
FULL = {"headline": {"test": 2055}, "dialect": {"test": 2000, "news": 800, "besstie": 1800}}


def main():
    out, calls, usd, tokens = {}, 0, 0.0, 0
    for task in ["headline", "dialect"]:
        per = {}
        for v in ["zero", "few"]:
            rows = [json.loads(l) for l in open(f"results/opus-pilot/{task}-val-{v}-low.jsonl")]
            warm = [r for r in rows if v == "zero" or r["usage"]["cache_read_input_tokens"] > 0]
            u = [r["usage"] for r in warm]
            per[v] = {"pilot_calls": len(rows), "cost_per_call": sum(map(cost, u)) / len(u),
                      "tokens_per_call": sum(x["input_tokens"] + x["cache_creation_input_tokens"] + x["cache_read_input_tokens"] + x["output_tokens"] for x in u) / len(u),
                      "median_seconds": pd.Series([r["seconds"] for r in rows]).median()}
        n_test = sum(FULL[task].values())
        c = 2 * TUNE[task] + n_test
        dollars = TUNE[task] * (per["zero"]["cost_per_call"] + per["few"]["cost_per_call"]) + n_test * per["few"]["cost_per_call"]
        tok = TUNE[task] * (per["zero"]["tokens_per_call"] + per["few"]["tokens_per_call"]) + n_test * per["few"]["tokens_per_call"]
        out[task] = {"variants": per, "calls": c, "usd_list_price": round(dollars, 2), "million_tokens": round(tok / 1e6, 1)}
        calls, usd, tokens = calls + c, usd + dollars, tokens + tok
    sec = max(v["median_seconds"] for t in out.values() for v in t["variants"].values())
    out["total"] = {"calls": calls, "usd_list_price": round(usd, 2), "million_tokens": round(tokens / 1e6, 1), "hours_with_2_at_a_time": round(calls * sec / 2 / 3600, 1)}
    if Path("data/headline/train.jsonl").exists():
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
        h = pd.read_json("data/headline/train.jsonl", lines=True)
        d = pd.read_json("data/dialect/train.jsonl", lines=True)
        n = lambda s: sum(len(x) for x in t(s.tolist())["input_ids"])
        out["training_tokens_per_epoch"] = {"headline": n(h.a) + n(h.b), "dialect": n(d.text)}
    Path("results/estimate.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
