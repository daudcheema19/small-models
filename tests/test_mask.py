import json
from pathlib import Path

import pytest
from py_mini_racer import MiniRacer

from dialect.mask import mask

CASES = {
    "Brisbane was hot. I went to Bunnings on Saturday arvo and spent £20 with John Smith-Jones.":
        "[NAME] was hot. I went to [NAME] on [NAME] arvo and spent [NUM] with [NAME].",
    "Reading is fun. The colour is grey.": "Reading is fun. The colour is grey.",
    "Mail bob@example.com or see www.example.co.uk today": "Mail [LINK] or see [LINK] today",
    "He paid 500 rupees in india.": "He paid [NUM] [MONEY] in [NAME].",
    "I'm sure I'd go.": "I'm sure I'd go.",
}


@pytest.mark.parametrize("raw,want", CASES.items())
def test_examples(raw, want):
    assert mask(raw) == want


def test_no_digits_or_links_survive():
    out = mask("Call 0400 123 456, visit https://x.org/a?b=1 or @someone #tag 12/03/2014 $5,000.50")
    assert not any(c.isdigit() for c in out) and "someone" not in out and "x.org" not in out


def test_browser_version_matches():
    js = MiniRacer()
    js.eval("var module;" + Path("dialect/mask.js").read_text())
    places = Path("dialect/places.txt").read_text().split()
    js.eval(f"const m = makeMask({json.dumps(places)}, {Path('dialect/mask_words.json').read_text()});")
    texts = list(CASES)
    f = Path("data/dialect/test.jsonl")
    if f.exists():
        texts += [json.loads(l)["raw"] for l in f.read_text().splitlines()]
    out = json.loads(js.eval(f"JSON.stringify({json.dumps(texts)}.map(m))"))
    diff = [(t, mask(t), o) for t, o in zip(texts, out) if mask(t) != o]
    assert not diff, diff[:3]
