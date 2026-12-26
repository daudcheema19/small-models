# Write-up (phase 1: data and baselines)

No model has been trained yet. Intervals are 95% bootstrap intervals.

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

The same training with other random seeds, all pairs: Qwen3-0.6B 63.5%, 63.8%; SmolLM2-360M 64.5%, 65.3%.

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

## Opus

Only a pilot: 20 validation examples (5 for each task, with and without examples in the prompt), through the Claude Code CLI with
`claude-opus-5-6`, low effort, no tools and no settings. All 20 answers were in the right format. Five examples per prompt say nothing
about accuracy, so none is reported. The median call took about 1.5 seconds including the CLI's start-up and cost about
$0.006-0.008 at list prices.

## What went wrong

- The first country labels were poor: endings like `com.ng` were counted as one website, and Wikidata gave `.com` sites the country of
  a branch office (drugs.com as New Zealand). Now only the country domain counts outside the US, except for news outlets.
- `blogspot.co.uk` is not a British blog: Google sent readers of any blog to their own country's address. Blog hosts are left out.
- The Opus pilot covers only low effort. More effort may score better and would cost more; validation should decide.
