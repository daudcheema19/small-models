# GPU plan

**Approved and running since 2026-12-25.** The gatekeeper now has a `gpu train` mode. Measured (`results/speed.json`): the largest job
(Qwen3-0.6B, dialect) takes 0.45 s per step and 10.6 GB, and the full plan about 11.9 hours. The memory estimate below was too low:
the first dialect run ran out of GPU memory, so large batches are now split into parts of at most 4,000 tokens. The rest of this
file is the plan as it was before the measurements.

## What would run

| | Tokens per epoch (measured) | Planned |
|---|---|---|
| Headlines | 2.2 million (55,422 pairs) | 3 epochs per run |
| Dialect | 8.4 million (72,241 passages) | 3 epochs per run |

Models, all Apache 2.0, plain transformers that export to ONNX:

| Model | Role | Browser download (published ONNX files of the same architecture) |
|---|---|---|
| Qwen3-0.6B-Base | best small-model score | 570-620 MB: desktop only |
| SmolLM2-360M | demo candidate | 270-370 MB |
| SmolLM2-135M | phone candidate | 120-140 MB |

Validation decides which one the demo uses. Considered and left out: Gemma 3 (own licence with use restrictions), LFM2.5 and
MobileLLM (non-standard licences), Qwen3.5-0.8B and Granite 4 (newer hybrid layers, more export risk for no clear need).

## Memory and time

Estimates, not measurements. The first 10 minutes on the GPU would be a speed and memory test, and the plan is redone if it is off.

- **GPU memory:** 6-9 GB for the 0.6B model in bf16 with LoRA rank 16, batch 32, up to 256 tokens. That does not fit beside Boreal
  or a chat model, so Boreal has to be offline.
- **Speed:** I assume 7,000 tokens/s for the 0.6B model, about a third of the card's rated bf16 speed.
- **One run, 0.6B:** dialect about 1 hour, headlines about 16 minutes. SmolLM2-360M takes about 60% of that, 135M about 25%.
- **All of it:** for each task, 3 settings on the 0.6B, 2 on the 360M, 1 on the 135M, and 2 repeats of the best with other seeds: about
  9 hours. A minimum version (one run per model and task) is about 2.5 hours.
- **RAM:** about 4 GB of WSL's 26 GB. **Disk:** under 5 GB with models and checkpoints.

It does not have to be one block. Training saves a checkpoint every 200 steps and when told to stop, and the same command
carries on; a test checks that a stopped and resumed run ends with the same weights as an uninterrupted one.

## How to take the GPU safely

The gatekeeper (`~/llm/README.md`) has modes for Boreal, chat models, video and Boreal lab tests, but none for training. Starting
training without it knowing is the thing to avoid: on a reclaim it would start Boreal while training still fills the card, and
Boreal could fail to load.

**Suggested: add a `train` mode to the gatekeeper.** It would be a lease like the others, except that no model is loaded:

1. `gpu request --train 240 "small-models"` follows the normal rules (refused if Boreal is busy or protected), stops Boreal, checks
   the card is empty and starts nothing.
2. The gatekeeper itself starts the job, as a systemd user unit with a fixed name and a time limit, so it always knows what to stop.
   The unit runs `train.py` with a memory cap and low CPU priority.
3. On `gpu reclaim`, `gpu protect` or the end of the lease it sends SIGTERM. `train.py` finishes its step, saves and exits; that
   should take a few seconds. After 60 seconds it is killed; at most 200 steps are lost.
4. Boreal starts only once the process is gone and `nvidia-smi` shows the memory free.
5. If the job ends or crashes, the lease is released and Boreal comes back straight away. The 15-minute idle rule does not apply
   while the job runs.
6. Before the first real run: test with a stand-in job that only holds memory, including a reclaim in the middle, and check that
   Boreal comes back and answers a search.

This changes `~/llm`, which this project may not touch, so Daud (or an agent they allow) would make the change.

**Without changing the gatekeeper:** request a video lease (8 hours at most), queue no clips, and train beside the idle ComfyUI, with a
watcher that stops training as soon as `/gpu/status` leaves `video`. This is weaker: the gatekeeper does not know about
training, so nothing checks that the card is empty before Boreal starts, and a video request from someone else would collide. How
much memory idle ComfyUI holds is not known. I would use it only for the 10-minute speed test, if at all.

**Not on this PC:** a rented GPU for about 9 hours. No risk to Boreal, but it needs an account and money, and uploads the training data.

## Decisions for Daud

1. Which way to take the GPU (suggested: the `train` mode).
2. When Boreal may be offline and for how long: about 9 hours in total, in blocks of any length, or about 2.5 for the minimum version.
3. The full Opus run (see STATUS and `results/estimate.json`).
