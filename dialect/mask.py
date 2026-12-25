"""Hide names, places, numbers, money and links, so a guess has to come from the way something is written.

No language model is involved, so dialect/mask.js can do exactly the same in the browser (tests compare the two).
- links, e-mail addresses, @names and hashtags -> [LINK]
- numbers, prices, dates and postcodes -> [NUM]; currency words -> [MONEY]
- country and nationality words, any case -> [NAME]
- capitalised words inside a sentence -> [NAME]; at the start of a sentence only if they are a known place
  or appear capitalised inside another sentence of the same text and never in lower case
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
PLACES = set((HERE / "places.txt").read_text().split())
WORDS = json.loads((HERE / "mask_words.json").read_text())
NATIONS, MONEY, KEEP = set(WORDS["nations"]), set(WORDS["money"]), set(WORDS["keep"])

TOKEN = re.compile(
    r"(?P<link>(?:https?://|www\.)\S+|\S+@\S+|[@#][A-Za-z0-9_]+|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|co|uk|au|nz|ie|za|ca|us|edu|gov|info|biz)\b(?:/\S*)?)"
    r"|(?P<num>[£$€₹]?\s?[A-Za-z]{0,3}[0-9][A-Za-z0-9]*(?:[.,:/-][0-9][A-Za-z0-9]*)*%?)"
    r"|(?P<word>[A-Za-zÀ-ÖØ-öø-ſ]+(?:['’][A-Za-zÀ-ÖØ-öø-ſ]+)*)"
    r"|(?P<space>\s+)"
    r"|(?P<other>.)", re.S)


def base(word):
    """Lower case without a possessive ending."""
    return re.sub(r"['’]s$", "", word.lower())


def tokens(text):
    """[kind, text, starts_sentence]. A sentence starts after . ! ? : or a line break, or at the beginning."""
    out, start = [], True
    for m in TOKEN.finditer(text):
        kind, t = m.lastgroup, m.group()
        out.append([kind, t, start])
        if kind == "space":
            start = start or "\n" in t
        elif kind == "other":
            start = True if t in ".!?:•|" else start  # quotes, brackets and dashes do not end the start
        else:
            start = False
    return out


def mask(text):
    toks = tokens(text)
    lower = {base(t) for k, t, _ in toks if k == "word" and t[0].islower()}
    inside = {base(t) for k, t, s in toks if k == "word" and not s and t[0].isupper()} - lower
    out = []
    for kind, t, start in toks:
        if kind == "link":
            t = "[LINK]"
        elif kind == "num":
            t = (t[0] if t[0].isspace() else "") + "[NUM]"
        elif kind == "word":
            b = base(t)
            if b in NATIONS:
                t = "[NAME]"
            elif b in MONEY:
                t = "[MONEY]"
            elif t[0].isupper() and t.lower() not in KEEP:
                if not start or (b in PLACES and b not in lower) or b in inside or (len(t) > 1 and t.isupper()):
                    t = "[NAME]"
        elif kind == "other" and t in "£$€₹":
            t = "[MONEY]"
        out.append(t)
    s = "".join(out)
    s = re.sub(r"\[NAME\](?:[ \t]*[-–&,/.]?[ \t]*\[NAME\])+", "[NAME]", s)
    s = re.sub(r"\[NUM\](?:[ \t]*[-–,/.]?[ \t]*\[NUM\])+", "[NUM]", s)
    return re.sub(r"\s+", " ", s).strip()
