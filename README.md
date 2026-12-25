# Two small language models against Claude Opus

Can a language model small enough to run in a browser do one narrow job as well as a very large one? Two tests:

1. **Headlines:** given two headlines from a real A/B test, pick the one that got more clicks.
2. **Dialect:** guess which of eight countries a piece of English comes from by how it is written.

**Status:** data, frozen test sets, baselines and training code are done. The models are not trained yet, and Opus has only been
tried on 20 validation examples. See [WRITEUP.md](WRITEUP.md) for numbers so far, [DATA.md](DATA.md) for sources and licences and
[GPU_PLAN.md](GPU_PLAN.md) for what comes next.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 4 GB of disk (about 10 GB while FineWeb files are being filtered). No GPU.

```
uv sync --all-groups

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

Training (CPU unless `--allow-gpu` is given; carries on after a stop):

```
uv run --group train python train.py headline --model HuggingFaceTB/SmolLM2-135M --steps 20 --batch 8 --out runs/smoke
```

## Layout

| Path | What |
|---|---|
| `headline/`, `dialect/` | data pipeline, baselines, Opus prompts; `frozen/` holds the test sets and their hashes, `results/` the scores |
| `common/` | scoring with confidence intervals, duplicate search, Opus runner, usage estimate |
| `train.py` | LoRA training for both tasks |
| `tests/` | metrics, masking (Python against the browser version), no overlap between splits, stop and resume |
