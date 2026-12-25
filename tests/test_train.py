"""Training on CPU with a tiny random model: it learns, stops and carries on exactly, and is symmetric."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

import train

if not Path("data/headline/train.jsonl").exists():
    pytest.skip("data not built", allow_module_level=True)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaModel, PreTrainedTokenizerFast
    d = tmp_path_factory.mktemp("tiny")
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    text = [json.loads(l)["a"] for l in open("data/headline/val.jsonl")]
    t.train_from_iterator(text, trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<pad>"]))
    PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", pad_token="<pad>").save_pretrained(d)
    torch.manual_seed(0)
    LlamaModel(LlamaConfig(vocab_size=600, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                           max_position_embeddings=512)).save_pretrained(d)
    return str(d)


def args(task, tiny, out, steps, *more):
    return [task, "--model", tiny, "--out", str(out), "--steps", str(steps), "--batch", "8", "--limit-val", "40", "--threads", "1",
            "--save-every", "5", "--eval-every", "10", *more]


@pytest.mark.parametrize("task", ["headline", "dialect"])
def test_can_overfit_a_few_examples(task, tiny, tmp_path):
    train.main(args(task, tiny, tmp_path, 150, "--limit-train", "16", "--lr", "0.01", "--dropout", "0", "--eval-every", "150", "--save-every", "150"))
    c = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert c["log"][-1]["train_loss"] < (0.45 if task == "headline" else 1.2)


def test_stop_and_resume_gives_the_same_model(tiny, tmp_path):
    train.main(args("headline", tiny, tmp_path / "a", 30))
    cmd = [sys.executable, "train.py", *args("headline", tiny, tmp_path / "b", 30)]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
    while not (tmp_path / "b/checkpoint.pt").exists():
        assert p.poll() is None
        time.sleep(0.02)
    p.send_signal(signal.SIGTERM)
    p.wait(60)
    mid = torch.load(tmp_path / "b/checkpoint.pt", weights_only=False)["step"]
    assert 5 <= mid
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    a, b = (torch.load(tmp_path / x / "checkpoint.pt", weights_only=False) for x in "ab")
    assert a["step"] == b["step"] == 30
    for k in a["lora"]:
        assert torch.allclose(a["lora"][k], b["lora"][k], atol=1e-6), k


def test_swapping_headlines_flips_the_answer(tiny):
    from transformers import AutoModel, AutoTokenizer
    a = train.parse(args("headline", tiny, "unused", 1))
    m = train.Scorer(AutoModel.from_pretrained(tiny), 1).eval()
    tok = AutoTokenizer.from_pretrained(tiny)
    tok.padding_side = "right"
    items = [("You won't believe this", "Short"), ("A much longer headline about a dog", "Cats")]
    with torch.no_grad():
        s, r = train.scores(m, tok, items, a), train.scores(m, tok, [x[::-1] for x in items], a)
    assert torch.allclose(s, -r, atol=1e-5)


def test_gpu_is_off_by_default():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and train.parse(["dialect", "--model", "x", "--out", "y"]).device == "cpu"


def test_split_batches_give_the_same_gradients(tiny, tmp_path):
    for name, limit in [("a", 0), ("b", 60)]:
        train.main(args("headline", tiny, tmp_path / name, 5, "--dropout", "0", "--max-tokens", str(limit)))
    a, b = (torch.load(tmp_path / x / "checkpoint.pt", weights_only=False)["lora"] for x in "ab")
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)


def test_split_batch_respects_the_limit():
    import numpy as np
    n = np.random.default_rng(0).integers(10, 200, 100)
    idx = np.arange(5, 60)
    parts = train.split_batch(idx, n, 400)
    assert sorted(np.concatenate(parts)) == list(idx) and all(len(p) * n[p].max() <= 400 for p in parts) and len(parts) > 5
