"""Accuracy, size and speed of an exported model on CPU, the way the browser runs it (one text at a time).
.venv-export/bin/python shrink_eval.py runs/gpu/dialect-smol360-lr1 q4 --sets val test    Writes <run>/onnx/<file>-<set>.jsonl"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

import train as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("file")
    ap.add_argument("--sets", nargs="+", default=["val"])
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    args = json.loads((a.run / "summary.json").read_text())["args"]
    task, path = args["task"], a.run / "onnx" / f"{a.file}.onnx"
    o = ort.SessionOptions()
    o.intra_op_num_threads = a.threads
    s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    tok = AutoTokenizer.from_pretrained(args["model"], revision=args["revision"])
    for split in a.sets:
        d, items, y = T.load(task, split)
        out, n = [], 0
        t = time.time()
        for item in items:
            r = [s.run(None, {"ids": np.array([tok(x, truncation=True, max_length=args["max_len"])["input_ids"]], np.int64)})[0][0] for x in item]
            n += len(r)
            if task == "headline":
                out.append(float(1 / (1 + np.exp(r[1][0] - r[0][0]))))
            else:
                e = np.exp(r[0] - r[0].max())
                out.append((e / e.sum()).tolist())
        sec = time.time() - t
        p = np.array(out)
        with open(path.with_name(f"{a.file}-{split}.jsonl"), "w") as f:
            f.writelines(json.dumps({"id": i, "p": np.round(v, 5).tolist()}) + "\n" for i, v in zip(d.id, p))
        print(json.dumps({"run": a.run.name, "file": a.file, "set": split, "mb": round(path.stat().st_size / 1e6), "ms_per_text": round(1000 * sec / n, 1),
                          **{k: round(v, 4) for k, v in T.val_metrics(task, p, y).items()}}), flush=True)


if __name__ == "__main__":
    main()
