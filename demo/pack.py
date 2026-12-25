"""Cut a model into 20 MB parts (Cloudflare serves files up to 25 MB) with a manifest.
.venv-export/bin/python -m demo.pack headline runs/gpu/headline-smol135-hard/onnx/q4.onnx"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

PART = 20_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["headline", "dialect"])
    ap.add_argument("onnx", type=Path)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    out = Path("demo") / a.task / "model"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    b = a.onnx.read_bytes()
    parts = []
    for i in range(0, len(b), PART):
        p = b[i:i + PART]
        name = f"part{i // PART:02d}.bin"
        (out / name).write_bytes(p)
        parts.append({"file": name, "bytes": len(p), "sha256": hashlib.sha256(p).hexdigest()})
    m = {"name": a.name, "task": a.task, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "temperature": a.temperature,
         "max_len": 64 if a.task == "headline" else 256, "parts": parts}
    (out / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    print(a.task, len(parts), "parts", round(len(b) / 1e6), "MB")


if __name__ == "__main__":
    main()
