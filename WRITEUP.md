# Write-up

Intervals are 95% bootstrap intervals; for dialect they are resampled by website, since passages from one site are alike. The tables come
from `python -m common.tables`, which reads the committed result files.

## Headlines

**Task.** Two headlines from one Upworthy A/B test, same story and picture. Which got the higher click rate?

**Data.** 55,422 training pairs from 7,700 tests, 1,500 validation pairs and 2,055 test pairs (one per test). The official holdout
file could not be used as it was: 70% of its usable tests share a headline with the other files. Removing every related test cost 3,469
training tests.

**Many pairs are close to coin flips.** Only 28% of test pairs differ at p < 0.05. Even someone who always knew the truly better
headline would disagree with the recorded winner on about a fifth of the pairs, because the recorded click rates are noisy. I estimate
that limit by fitting the spread of true differences on training and validation data and adding each pair's sampling noise. It assumes
true differences are symmetric around zero and it is an estimate, not a hard bound.

<!-- headline -->
| Pairs | Number | Longer headline | Bag of words | Estimated limit |
|---|---|---|---|---|
| All | 2,055 | 52.5% (50.3-54.6) | 60.2% (58.1-62.4) | 77.8% |
| p < 0.05 | 573 | 53.6% (49.6-57.8) | 68.1% (64.0-71.9) | 96.5% |
| p < 0.01 | 331 | 54.1% (48.6-59.5) | 70.7% (65.9-75.5) | 98.7% |
| p < 0.001 | 177 | 50.8% (44.1-57.6) | 74.6% (67.8-80.8) | 99.5% |
| p >= 0.05 | 1,482 | 52.0% (49.5-54.7) | 57.1% (54.6-59.5) | 70.5% |
| Click rates under 10% apart | 329 | 48.0% (42.5-53.2) | 52.6% (47.1-57.8) | 55.9% |
| 10-25% apart | 449 | 52.8% (48.1-57.5) | 57.5% (53.0-61.9) | 68.2% |
| 25-50% apart | 500 | 55.6% (51.4-60.0) | 58.0% (53.6-62.2) | 79.9% |
| 50% or more apart | 777 | 52.1% (48.6-55.6) | 66.4% (63.2-69.6) | 91.2% |

Always answering A gets 50.7%.
<!-- end -->

"Bag of words" is logistic regression on the difference in words and letter groups.

**Fine-tuned models against Opus.** Each model gives a headline one score, and the higher score wins, so the order of the two never
matters. Settings were chosen on validation; the rules are in [MODEL_CHOICE.md](MODEL_CHOICE.md).

<!-- headline-final -->
| | All 2,055 pairs | p < 0.05 (573) | p >= 0.05 (1,482) |
|---|---|---|---|
| Qwen3-0.6B | 63.5% (61.5-65.6) | 76.3% (72.6-79.8) | 58.6% (56.0-61.1) |
| SmolLM2-360M | 64.5% (62.2-66.5) | 77.8% (74.4-81.2) | 59.4% (56.8-61.9) |
| SmolLM2-135M | 63.8% (61.8-65.8) | 74.5% (71.0-78.0) | 59.7% (57.1-62.2) |
| SmolLM2-135M shrunk to 87 MB (the demo) | 64.3% (62.2-66.4) | 74.0% (70.2-77.7) | 60.6% (58.0-63.2) |
| Claude Opus 5.6 | 61.3% (59.2-63.4) | 70.2% (66.1-74.0) | 57.8% (55.4-60.5) |
| Bag of words | 60.2% (58.1-62.4) | 68.1% (64.0-71.9) | 57.1% (54.6-59.5) |
| Estimated limit | 77.8% | 96.5% | 70.5% |

Accuracy minus that of Opus on the same pairs:

| | All pairs | p < 0.05 |
|---|---|---|
| Qwen3-0.6B | +2.3 points (-0.3 to +4.9) | +6.1 points (+1.2 to +10.8) |
| SmolLM2-360M | +3.3 points (+0.5 to +5.8) | +7.7 points (+3.0 to +12.0) |
| SmolLM2-135M | +2.5 points (-0.1 to +5.1) | +4.4 points (-0.2 to +9.2) |

The same training with other random seeds, all pairs: Qwen3-0.6B 63.5%, 63.8%, 64.8%; SmolLM2-360M 64.5%, 65.3%, 64.5%.

Opus cost $6.42 per 1,000 pairs at list prices and took 1.9 s per pair (median), which includes starting the command-line tool; the API part was 0.9 s.
<!-- end -->

- All three small models score above Opus. Over all pairs the lead is small, and for some of the models it could be chance. On pairs
  with a clear winner it is larger.
- This is a narrow win. The small models saw 55,422 pairs from this very site; Opus got a description of the task. Giving Opus 16 examples, or more
  effort, did not help on validation (118 and 116 of 200, against 121 with neither).
- Opus may have seen Upworthy headlines, or this public archive, in its training. That could only help it here.
- Size hardly matters: the 135M model is about as good as one four times larger. Even the best are far from the estimated limit. The headline alone
  may not hold enough, or the limit may be set too high.
- What didn't help: training on the chance that a headline is truly better, instead of on the recorded winner, gave no better validation log loss.

## Dialect

**Task.** Guess the country (US, UK, Canada, Australia, New Zealand, Ireland, India, South Africa) from 40 or more words. The label is
the country of the website, so some are wrong, and I have not measured how many.

**Is it dialect or topic?** Names, places, numbers, money and links are masked, no website is in two splits, and there are two harder
tests: news sites (none in training) and BESSTIE (Google reviews and Reddit posts from the UK, Australia and India).

<!-- dialect -->
| Baseline | New websites | News sites | BESSTIE, best of its 3 countries |
|---|---|---|---|
| Chance | 12.5% | 12.5% | 33.3% |
| Words and letter groups, masked | 35.8% (33.7-37.9) | 35.9% (32.2-39.7) | 54.3% (52.0-56.5) |
| Words, masked | 35.9% (33.9-38.0) | 31.2% (28.0-34.8) | 52.4% (50.2-54.7) |
| Grammar and spelling only, masked | 26.6% (24.6-28.5) | 21.1% (18.4-24.1) | 44.8% (42.6-47.1) |
| Words, **not** masked | 46.2% (44.0-48.4) | 47.6% (44.2-51.4) | 58.4% (56.1-60.7) |

On new websites, the first baseline has the right country in its top two 55% of the time, and the right one of five wider regions (such as Britain and Ireland) 51.1% (48.9-53.2) of the time. Its stated confidence is off by 9 points on average, so percentages in the demo will need calibrating.
<!-- end -->

- Without masking the score is about 10 points higher. That part came from names, places and numbers, not from dialect.
- With masking, many of the strongest words are dialect or spelling: *whilst* (UK), *per cent* (Australia), *as per* and *hence* (India),
  *delighted to* and *avail of* (Ireland), *whānau* (New Zealand). Others are still topics: *hockey* (Canada), *hurling* (Ireland), *safari*
  (South Africa). Masking does not remove topic.
- Grammar words, spelling endings and punctuation alone beat chance on every test, so some of the signal is not topic.
- The score on BESSTIE is lower than on websites. Short informal posts are what visitors will type, so expect the demo to be worse
  than the headline number.

**Fine-tuned models.** A classifier on top of each model picks one of the eight countries. BESSTIE has only three of them, but here every
model still chooses from all eight.

<!-- dialect-final -->
| | New websites (2,000) | News sites (800) | BESSTIE (1,800) |
|---|---|---|---|
| Qwen3-0.6B | 43.0% (40.8-45.1) | 45.9% (42.0-49.9) | 36.2% (34.0-38.4) |
| SmolLM2-360M | 45.5% (43.4-47.5) | 48.6% (44.6-52.8) | 39.1% (36.8-41.4) |
| SmolLM2-135M | 40.6% (38.5-42.6) | 41.6% (38.0-45.4) | 35.9% (33.8-38.2) |
| SmolLM2-360M shrunk to 4 bits | 44.1% (41.9-46.1) | 45.4% (41.4-49.4) | 36.3% (34.1-38.6) |
| Words and letter groups | 35.8% (33.7-37.9) | 35.9% (32.2-39.7) | 27.2% (25.2-29.2) |
| Chance | 12.5% | 12.5% | 12.5% |

Share of each country's passages guessed right, new websites:

| | US | UK | CA | AU | NZ | IE | IN | ZA |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-360M | 74% | 48% | 52% | 31% | 29% | 15% | 77% | 37% |
| Words and letter groups | 54% | 35% | 33% | 25% | 28% | 26% | 56% | 29% |

On new websites SmolLM2-360M has the right country in its top two 65% of the time, and the right one of five wider regions 59.7% (57.6-61.9) of the time.

The same training with other random seeds, new websites: Qwen3-0.6B 43.0%, 43.5%, 44.9%; SmolLM2-360M 45.5%, 45.1%, 45.4%.
<!-- end -->

- All three small models beat counting words on every test, and still get more than half of the websites wrong.
- Ireland is the weak spot: the best small model finds 15% of Irish passages, fewer than counting words does. India and the US are the easy ones.
- The 360M model scored higher than the larger Qwen3-0.6B on all three tests, and on new websites with every seed. They differ in training data as well as size, so this doesn't show that smaller is better.
- A larger LoRA rank (64 instead of 16) and a higher learning rate (3e-4 instead of 1e-4) gave worse validation log loss.

## How Opus was run

Through the Claude Code command-line tool with `claude-opus-5-6`, no tools and no settings, one item per call. On 200 validation items per task
I compared three prompts and kept the best: no examples with low effort for headlines (121 right; with 16 examples 118, and 116 at high effort),
and examples with high effort for dialect (145 right, the same as low effort with examples; 144 without examples). Differences this small are
noise, so a better prompt may exist. Costs are worked out from list prices. No model was trained on Opus's answers.

## What went wrong

- The first country labels were poor: endings like `com.ng` were counted as one website, and Wikidata gave `.com` sites the country of
  a branch office (drugs.com as New Zealand). Now only the country domain counts outside the US, except for news outlets.
- `blogspot.co.uk` is not a British blog: Google sent readers of any blog to their own country's address. Blog hosts are left out.
- My GPU memory estimate for the 0.6B model was 6-9 GB. The first dialect run ran out at 16 GB. Large batches are now split, and the peak is 10.6 GB.
- The Transformers library fetched optional GPU code that needs a C compiler this PC doesn't have, so runs failed until that was switched off.
- Two test trainings at once used about 7 GB of RAM, over the 3 GB limit set for this project.
- The Opus run hit the subscription's usage limit near the end of the headline test. It stopped, kept its answers and went on later in smaller blocks.
- The browser's tokenizer first disagreed with Python on digits. A test now compares the two.
