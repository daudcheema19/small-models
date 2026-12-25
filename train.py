"""LoRA fine-tuning for both tasks. CPU by default; the GPU needs --allow-gpu.

headline: the model gives each headline one score, and P(A wins) = sigmoid(score A - score B). Swapping the two
          headlines always flips the answer, and a page can score any number of headlines.
dialect:  the model gives one score per country.

A checkpoint is written every --save-every steps and on SIGTERM or SIGINT; the same command carries on from it.
Example: uv run --group train python train.py headline --model HuggingFaceTB/SmolLM2-135M --steps 20 --out runs/smoke"""
import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

if "--allow-gpu" not in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
else:
    os.environ["HF_HUB_OFFLINE"] = "1"  # models are downloaded beforehand, pinned by revision
os.environ["USE_HUB_KERNELS"] = "NO"  # Transformers would otherwise fetch and run extra GPU code

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModel, AutoTokenizer

COUNTRIES = ["US", "UK", "CA", "AU", "NZ", "IE", "IN", "ZA"]


class Scorer(torch.nn.Module):
    """Language model body, last token, linear head."""

    def __init__(self, backbone, outputs):
        super().__init__()
        self.backbone = backbone
        self.head = torch.nn.Linear(backbone.config.hidden_size, outputs, dtype=torch.float32)
        torch.nn.init.zeros_(self.head.bias)
        torch.nn.init.normal_(self.head.weight, std=0.01)

    def forward(self, ids, mask):
        h = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.head(h[torch.arange(len(ids), device=ids.device), mask.sum(1) - 1].float())  # right padding


def soft_target(d):
    """Chance that A is truly better given its measured lead, so near-ties teach the model less than clear wins."""
    from headline.ceiling import TAUS, effect, fit, oracle_given_outcome
    x, s = effect(d)
    first = ~d.test.duplicated().to_numpy() & ~d.bad_window.to_numpy()
    p = oracle_given_outcome(x, s, fit(x[first], s[first]))
    return np.where(x > 0, p, 1 - p)


def load(task, split, soft=False):
    path = {"headline": "headline/frozen/test.jsonl"}.get(task) if split == "test" else None
    d = pd.read_json(path or f"data/{task}/{split}.jsonl", lines=True, dtype={"id": str, "test": str, "shard": str})
    if task == "headline":
        y = soft_target(d) if soft else (d.label == "A").astype(float).to_numpy()
        return d, list(zip(d.a, d.b)), torch.tensor(np.asarray(y), dtype=torch.float32)
    return d, [(t,) for t in d.text], torch.tensor([COUNTRIES.index(c) for c in d.country])


def scores(model, tok, batch, args):
    """headline: score A - score B, shape (n,). dialect: scores, shape (n, 8)."""
    flat = [t for item in batch for t in item]
    enc = tok(flat, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(args.device)
    with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
        s = model(enc.input_ids, enc.attention_mask)
    return s[0::2, 0] - s[1::2, 0] if args.task == "headline" else s


def split_batch(idx, lengths, limit):
    """Parts of a batch whose padded size stays under `limit` tokens, longest texts first. One part if limit is 0."""
    if not limit:
        return [idx]
    idx, parts = idx[np.argsort(-lengths[idx], kind="stable")], []
    while len(idx):
        n = max(1, int(limit // max(1, lengths[idx[0]])))
        parts.append(idx[:n])
        idx = idx[n:]
    return parts


def loss_fn(task, s, y, smooth):
    return F.binary_cross_entropy_with_logits(s, y) if task == "headline" else F.cross_entropy(s, y, label_smoothing=smooth)


@torch.no_grad()
def predict(model, tok, items, args):
    """Class probabilities; for headline, the chance that A wins."""
    model.eval()
    order = np.argsort([len(x[0]) for x in items], kind="stable")
    out = [None] * len(items)
    for i in range(0, len(items), args.batch * 2):
        idx = order[i:i + args.batch * 2]
        s = scores(model, tok, [items[j] for j in idx], args).float()
        p = torch.sigmoid(s) if args.task == "headline" else torch.softmax(s, -1)
        for j, v in zip(idx, p.cpu().tolist()):
            out[j] = v
    model.train()
    return np.array(out)


def val_metrics(task, p, y):
    y = y.numpy()
    if task == "headline":
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return {"accuracy": float(((p > 0.5) == (y > 0.5)).mean()), "log_loss": float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())}
    return {"accuracy": float((p.argmax(1) == y).mean()), "log_loss": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean())}


STOP = []  # filled by SIGTERM or SIGINT, for this run and any that would follow in the same process


def install_stop():
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: STOP.append(1))


def batches(lengths, size, seed, epoch):
    """Batches of similar length in random order; the same for the same seed and epoch."""
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(len(lengths))
    pool = size * 50
    order = np.concatenate([c[np.argsort(lengths[c], kind="stable")] for c in (order[i:i + pool] for i in range(0, len(order), pool))])
    parts = [order[i:i + size] for i in range(0, len(order), size)]
    return [parts[i] for i in rng.permutation(len(parts))]


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["headline", "dialect"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=0, help="0: use --epochs")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=0, help="tokens; 0: 64 for headlines, 256 for passages")
    ap.add_argument("--max-tokens", type=int, default=0, help="split batches above this many tokens, to save memory; 0: never")
    ap.add_argument("--soft-targets", action="store_true", help="headline: train on the chance that A is truly better")
    ap.add_argument("--smooth", type=float, default=0.05, help="dialect: label smoothing, because labels are noisy")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--predict", nargs="*", default=[], help="sets to write predictions for at the end, e.g. val test")
    ap.add_argument("--allow-gpu", action="store_true", help="only inside `gpu train`")
    a = ap.parse_args(argv)
    a.max_len = a.max_len or (64 if a.task == "headline" else 256)
    assert not a.allow_gpu or torch.cuda.is_available(), "--allow-gpu given but CUDA does not work"
    a.device = "cuda" if a.allow_gpu else "cpu"
    return a


def main(argv=None):
    args = parse(argv)
    install_stop()
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tok.padding_side = "right"
    tok.pad_token = tok.pad_token or tok.eos_token
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    base = AutoModel.from_pretrained(args.model, revision=args.revision, dtype=dtype)
    base.config.use_cache = False
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=args.dropout, target_modules="all-linear")
    model = Scorer(get_peft_model(base, lora), 1 if args.task == "headline" else len(COUNTRIES)).to(args.device)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    _, items, y = load(args.task, "train", args.soft_targets)
    _, vitems, vy = load(args.task, "val")
    if args.limit_train:
        items, y = items[:args.limit_train], y[:args.limit_train]
    if args.limit_val:
        vitems, vy = vitems[:args.limit_val], vy[:args.limit_val]
    lengths = np.array([sum(len(t) for t in x) for x in items])
    # Tokens an item takes in a padded batch: its longest text times its number of texts.
    sizes = None
    if args.max_tokens:
        n = np.array([min(args.max_len, len(e)) for e in tok([t for x in items for t in x])["input_ids"]])
        n = n.reshape(len(items), -1)
        sizes = n.max(1) * n.shape[1]
    per_epoch = math.ceil(len(items) / args.batch)
    total = args.steps or int(per_epoch * args.epochs)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))

    ckpt, step, log = out / "checkpoint.pt", 0, []
    fixed = {k: v for k, v in vars(args).items() if k not in ("save_every", "eval_every", "threads", "predict", "out", "device", "allow_gpu")}
    if ckpt.exists():
        c = torch.load(ckpt, map_location=args.device, weights_only=False)
        assert c["args"] == fixed, "this folder holds a run with other settings"
        set_peft_model_state_dict(model.backbone, c["lora"])
        model.head.load_state_dict(c["head"])
        opt.load_state_dict(c["opt"]), sched.load_state_dict(c["sched"])
        step, log = c["step"], c["log"]
        torch.set_rng_state(c["rng"].cpu())
        print(f"carrying on from step {step}", flush=True)

    def save():
        part = ckpt.with_suffix(".part")
        torch.save({"args": fixed, "step": step, "log": log, "lora": get_peft_model_state_dict(model.backbone), "head": model.head.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": torch.get_rng_state()}, part)
        part.replace(ckpt)

    t0, first, train_seconds = time.time(), step, 0.0
    model.train()
    while step < total and not STOP:
        epoch, pos = divmod(step, per_epoch)
        if step == first or pos == 0:
            plan = batches(lengths, args.batch, args.seed, epoch)
        idx = plan[pos]
        t1 = time.time()
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for part in split_batch(idx, sizes, args.max_tokens):  # gradients add up to those of the whole batch
            share = loss_fn(args.task, scores(model, tok, [items[i] for i in part], args), y[part].to(args.device), args.smooth) * (len(part) / len(idx))
            share.backward()
            loss = loss + share.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sched.step()
        step += 1
        if step == first + 1 and args.device == "cuda":
            torch.cuda.synchronize()
        train_seconds += time.time() - t1
        if step % max(1, min(50, args.eval_every)) == 0:
            print(f"step {step}/{total} loss {loss.item():.4f} {(time.time() - t0) / (step - first):.3f} s/step", flush=True)
        if step % args.eval_every == 0 or step == total:
            log.append({"step": step, "train_loss": round(loss.item(), 4), **val_metrics(args.task, predict(model, tok, vitems, args), vy)})
            print("val", json.dumps(log[-1]), flush=True)
            if log[-1]["log_loss"] <= min(e["log_loss"] for e in log):
                part = out / "best.part"
                torch.save({"step": step, "lora": get_peft_model_state_dict(model.backbone), "head": model.head.state_dict()}, part)
                part.replace(out / "best.pt")
        if step % args.save_every == 0 or step == total:
            save()
    if STOP and step < total:
        save()
        print(f"stopped at step {step}, checkpoint saved", flush=True)
        return 1
    if args.predict:
        c = torch.load(out / "best.pt", map_location=args.device)
        set_peft_model_state_dict(model.backbone, c["lora"])
        model.head.load_state_dict(c["head"])
    for name in args.predict:
        d, it, _ = load(args.task, name)
        P = predict(model, tok, it, args)
        with open(out / f"predictions-{name}.jsonl", "w") as f:
            for i, p in zip(d.id, P):
                f.write(json.dumps({"id": i, "p": np.round(p, 5).tolist()}) + "\n")
    peak = torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else None
    (out / "summary.json").write_text(json.dumps({"args": vars(args), "steps": step, "best": min(log, key=lambda e: e["log_loss"]), "seconds_this_run": round(time.time() - t0, 1),
                                                  "seconds_per_step": round(train_seconds / max(1, step - first), 4),
                                                  "peak_gpu_gb": peak, "log": log}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
