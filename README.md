# Two small language models against Claude Opus

Can a language model small enough to run in a browser do one narrow job as well as a very large one? Two tests:

1. **Headlines:** given two headlines from a real A/B test, pick the one that got more clicks.
2. **Dialect:** guess which of eight countries a piece of English comes from by how it is written.

See [WRITEUP.md](WRITEUP.md) for results and what didn't work, [DATA.md](DATA.md) for sources and licences and
[MODEL_CHOICE.md](MODEL_CHOICE.md) for how models were picked.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Checking the scores needs nothing else; data and baselines need about 10 GB of disk, training a GPU with 12 GB.

```
uv sync --all-groups

# Scores and tables from the saved predictions and Opus answers
uv run python evaluate.py
uv run python -m common.tables

# Headlines: put the three archive files from https://osf.io/jd64p/ in data/upworthy/
# as exploratory.csv, confirmatory.csv and holdout.csv (their hashes are checked)
uv run python -m headline.build
uv run python -m headline.baselines

# Dialect: put BESSTIE's CSV files in data/besstie/ as AU_train.csv, AU_validation.csv and so on
uv run python -m dialect.fetch 0 1 2 3 4 5
uv run python -m dialect.build
uv run python -m dialect.baselines

uv run pytest
```

`dialect/sites.csv` and `dialect/places.txt` are saved copies; `dialect.wikidata` and `dialect.gazetteer` made them.

Training uses the CPU unless `--allow-gpu` is given, and carries on after a stop. All runs, in order:

```
uv run python gpu_jobs.py train --allow-gpu
```

Shrinking and the demos use a second environment, because they need other packages:

```
UV_PROJECT_ENVIRONMENT=.venv-export uv sync --all-groups
SETS="val test" scripts/shrink.sh runs/gpu/headline-smol135-hard
uv run python -m demo.pack headline runs/gpu/headline-smol135-hard/onnx/q4.onnx
uv run python -m demo.build && uv run python -m demo.results
.venv-export/bin/python -m demo.check                 # opens both pages in Chromium
python3 -m http.server -d demo                        # then open /headline/ or /dialect/
```

The demos are plain files with no server. The model files (`demo/*/model/*.bin`) are not in git.

## Layout

| Path | What |
|---|---|
| `headline/`, `dialect/` | data pipeline, baselines, Opus prompts; `frozen/` holds the test sets and their hashes, `results/` the scores |
| `common/` | scoring with confidence intervals, duplicate search, Opus runner, usage estimate |
| `train.py`, `gpu_jobs.py` | LoRA training for both tasks, and the list of runs |
| `evaluate.py`, `results/` | final scores; saved predictions and Opus answers |
| `export.py`, `shrink_eval.py` | 4-bit version for the browser, and its accuracy |
| `demo/` | the two pages, the tokenizer and model runner in JavaScript, and the browser check |
| `tests/` | metrics, masking (Python against the browser version), no overlap between splits, stop and resume |

## Licence

The code is under the [MIT License](LICENSE). The data and the models it builds on keep their own licences, listed in [DATA.md](DATA.md) and
[MODEL_CHOICE.md](MODEL_CHOICE.md).
