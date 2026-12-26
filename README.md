# Small language models against Claude Opus on headlines

Can a language model small enough to run in a browser do one narrow job as well as a very large one? The job: given two headlines from a
real A/B test, pick the one that got more clicks.

| Correct answers on the frozen test set | Best small model | In the demo | Claude Opus 5.6 | Counting words |
|---|---|---|---|---|
| 2,055 pairs (chance 50%, estimated limit 78%) | 64.5% | 64.3% (87 MB) | 61.3% | 60.2% |

Fine-tuning gave a narrow win. The small models had 55,422 examples from the same site; Opus had a description of the task.

See [WRITEUP.md](WRITEUP.md) for results and what didn't work, [DATA.md](DATA.md) for sources and licences and
[MODEL_CHOICE.md](MODEL_CHOICE.md) for how models were picked.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Checking the scores needs nothing else; data and baselines need about 10 GB of disk, training a GPU with 12 GB.

```
uv sync --all-groups

# Scores and tables from the saved predictions and Opus answers
uv run python evaluate.py
uv run python -m common.tables

# Put the three archive files from https://osf.io/jd64p/ in data/upworthy/
# as exploratory.csv, confirmatory.csv and holdout.csv (their hashes are checked)
uv run python -m headline.build
uv run python -m headline.baselines

uv run pytest
```

Training uses the CPU unless `--allow-gpu` is given, and carries on after a stop. All runs, in order:

```
uv run python gpu_jobs.py train --allow-gpu
```

Shrinking and the demo use a second environment, because they need other packages:

```
UV_PROJECT_ENVIRONMENT=.venv-export uv sync --all-groups
SETS="val test" scripts/shrink.sh runs/gpu/headline-smol135-hard
uv run python -m demo.pack headline runs/gpu/headline-smol135-hard/onnx/q4.onnx
uv run python -m demo.build && uv run python -m demo.results
.venv-export/bin/python -m demo.check                 # opens the page in Chromium
python3 -m http.server -d demo                        # then open /headline/
```

The demo is plain files with no server. The model files (`demo/*/model/*.bin`) are not in git.

## Layout

| Path | What |
|---|---|
| `headline/` | data pipeline, baselines, Opus prompts; `frozen/` holds the test set and its hash, `results/` the scores |
| `common/` | scoring with confidence intervals, duplicate search, Opus runner, usage estimate |
| `train.py`, `gpu_jobs.py` | LoRA training, and the list of runs |
| `evaluate.py`, `results/` | final scores; saved predictions and Opus answers |
| `export.py`, `shrink_eval.py` | 4-bit version for the browser, and its accuracy |
| `demo/` | the page, the tokenizer and model runner in JavaScript, and the browser check |
| `tests/` | metrics, the browser tokenizer against Python, no overlap between splits, stop and resume |

## Licence

The code is under the [MIT License](LICENSE). The data keeps its own licences, listed in [DATA.md](DATA.md).
The base models, SmolLM2 and Qwen3-0.6B, are under Apache 2.0.
