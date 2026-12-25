"""Compact tokenizer file for the browser. Run: python -m demo.tokenizer_data    (SmolLM2 135M and 360M share it)"""
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO, REV = "HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"


def data():
    t = json.loads(Path(hf_hub_download(REPO, "tokenizer.json", revision=REV)).read_text())["model"]
    tokens = [None] * len(t["vocab"])
    for k, i in t["vocab"].items():
        tokens[i] = k
    return {"tokens": tokens, "merges": [m if isinstance(m, list) else m.split(" ") for m in t["merges"]]}


if __name__ == "__main__":
    Path("demo/shared/tokenizer.json").write_text(json.dumps(data(), ensure_ascii=False, separators=(",", ":")))
