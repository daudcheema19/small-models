"""Files the pages need besides the model: word lists, game pairs, contour lines. Run: .venv/bin/python -m demo.build"""
import json
import math
from pathlib import Path

# Chosen by hand for harmless content from the test pairs with p < 0.01, before any model was trained.
GAME = ["66737028", "12971998", "51608398", "85063247", "80040786", "96139927", "92110656", "40593893", "67439539", "76137385"]


def contours():
    out = []
    for k in range(9):
        r, pts = 60 + 40 * k, []
        for i in range(48):
            t = 2 * math.pi * i / 48
            q = r * (1 + 0.10 * math.sin(3 * t + k / 3) + 0.06 * math.sin(5 * t - k / 2))
            pts.append(f"{410 + q * math.cos(t):.0f} {410 + 0.86 * q * math.sin(t):.0f}")
        out.append(f'<path d="M{" L".join(pts)}Z"/>')
    return '<div class="backdrop"><svg class="contours" viewBox="0 0 820 820" aria-hidden="true">' + "".join(out) + "</svg></div>"


def main():
    places = Path("dialect/places.txt").read_text().split()
    Path("demo/dialect/words.json").write_text(json.dumps({"places": places, "words": json.loads(Path("dialect/mask_words.json").read_text())}, ensure_ascii=False, separators=(",", ":")))
    Path("demo/dialect/mask.js").write_text(Path("dialect/mask.js").read_text())
    rows = {r["id"][-8:]: r for r in map(json.loads, Path("headline/frozen/test.jsonl").read_text().splitlines())}
    game = [{k: rows[i][k] for k in ["id", "a", "b", "clicks_a", "imp_a", "clicks_b", "imp_b"]} for i in GAME]
    Path("demo/headline/game.json").write_text(json.dumps(game, ensure_ascii=False, indent=1) + "\n")
    for t in ["headline", "dialect"]:
        p = Path(f"demo/{t}/index.html")
        s = p.read_text()
        a, b = s.index("<!-- contours -->"), s.index("<!-- /contours -->")
        p.write_text(s[:a] + "<!-- contours -->" + contours() + s[b:])


if __name__ == "__main__":
    main()
