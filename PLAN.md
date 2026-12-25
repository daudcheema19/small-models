# Plan

Two small language models (LoRA, about 1B parameters or less), each compared with Claude Opus on a frozen test set.

## Headlines (`headline/`)
- Data: Upworthy Research Archive (CC BY 4.0).
- Pairs from one A/B test with the same image and different headlines. Label: which got the higher click rate.
- Train and validation from the exploratory and confirmatory files, test from the holdout file. Split by test; stories that recur across files are removed from training.
- Tests from 25 June 2013 to 10 January 2014 have unreliable randomisation (authors' correction, 2024): never used for evaluation.
- Report accuracy overall, by size of the click difference, and by its statistical certainty. Estimate the ceiling an oracle would reach.

## Dialect (`dialect/`)
- Data: FineWeb pages (ODC-BY), labelled by the country of the website, not by any person. Second source for testing: BESSTIE (CC BY 4.0).
- Split by website. Names, places and numbers are masked.
- Checks that it learns dialect: masked against unmasked, a different genre, a different source.

## Shared (`common/`)
Scoring with bootstrap confidence intervals, training script, Opus runner, duplicate checks.

## Phases
1. CPU only: licences, data, frozen and hashed test sets, baselines, smoke-tested training, Opus pilot (20 examples at most), GPU_PLAN.md.
2. After approval: training, shrinking for the browser, full Opus run, demos, write-up.
