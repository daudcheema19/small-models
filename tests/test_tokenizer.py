"""The browser tokenizer gives the same ids as the original."""
import json
from pathlib import Path

from py_mini_racer import MiniRacer
from transformers import AutoTokenizer

from demo.tokenizer_data import REPO, REV


def test_same_ids_as_original():
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    texts = ["You Won't Believe  What 1,234 'Kids' Said… Then He'll cry 😀", "naïve whānau — “quote” [NAME] [NUM].", " lead\n\ttab  end ", "don't I'VE 50% off!!!", "n ٣٤ x ²½ Ⅳ ⅼx ① ᧐r 2015"]
    texts += [json.loads(l)["a"] for l in Path("headline/frozen/test.jsonl").read_text().splitlines()]
    f = Path("data/dialect/test.jsonl")
    if f.exists():
        texts += [json.loads(l)["text"] for l in f.read_text().splitlines()][:800]
    js = MiniRacer()
    js.eval("""var module; class TextEncoder { encode(s) { const u = unescape(encodeURIComponent(s)); return Uint8Array.from(u, c => c.charCodeAt(0)); } }""")
    js.eval(Path("demo/shared/tokenizer.js").read_text())
    js.eval(f"const enc = makeTokenizer({Path('demo/shared/tokenizer.json').read_text()});")
    got = json.loads(js.eval(f"JSON.stringify({json.dumps(texts)}.map(t => enc(t)))"))
    bad = [(t, a, b) for t, a, b in zip(texts, got, tok(texts)["input_ids"]) if a != b]
    assert not bad, (len(bad), bad[:2])
