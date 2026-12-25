"""Open both demos in Chromium at phone and desktop size, use them, and compare the scores with Python.
.venv-export/bin/python -m demo.check [--shots folder]"""
import argparse
import functools
import http.server
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from playwright.sync_api import sync_playwright
from transformers import AutoTokenizer

from demo.tokenizer_data import REPO, REV


def python_scores(task, texts):
    m = json.loads(Path(f"demo/{task}/model/manifest.json").read_text())
    s = ort.InferenceSession(b"".join(Path(f"demo/{task}/model/{p['file']}").read_bytes() for p in m["parts"]))
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    return [s.run(None, {"ids": np.array([tok(t)["input_ids"][:m["max_len"]]], np.int64)})[0][0].tolist() for t in texts]


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=Path)
    a = ap.parse_args()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory="demo"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url, problems = f"http://127.0.0.1:{srv.server_port}", []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM") or None, args=["--renderer-process-limit=1"])
        for size, opts in {"phone": p.devices["Pixel 7"], "desktop": {"viewport": {"width": 1280, "height": 900}}}.items():
            for task in ["headline", "dialect"]:
                ctx = b.new_context(**opts)
                page = ctx.new_page()
                page.set_default_timeout(15000)
                page.on("console", lambda m: m.type in ("error", "warning") and problems.append(f"{task} {size}: {m.text[:200]}"))
                page.on("pageerror", lambda e: problems.append(f"{task} {size}: {e}"))
                page.on("request", lambda r: r.url.startswith(url) or r.url.startswith(("blob:", "data:")) or problems.append(f"outside request {r.url}"))
                page.goto(f"{url}/{task}/")
                t = time.time()
                page.click("#load")
                page.wait_for_function("ready", timeout=120000)
                start = time.time() - t
                if task == "headline":
                    texts = ["Short one", "You Won't Believe What This 1 Dog Did Next…"]
                    page.click(".choice >> nth=0")
                    page.wait_for_selector("#next:not([hidden])")
                    page.click("#rank")
                else:
                    texts = ["The colour of the car park was grey, whilst [NAME] went to the shops for [NUM] minutes."]
                    page.click("#samples button >> nth=1")
                page.wait_for_selector(".bar.top")
                got = page.evaluate("t => engine.score(t)", texts)
                gap = float(np.abs(np.array(got["scores"]) - np.array(python_scores(task, texts))).max())
                wide = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                if gap > 0.15:
                    problems.append(f"{task} {size}: scores differ from Python by {gap:.3f}")
                if wide > 0:
                    problems.append(f"{task} {size}: page is {wide}px too wide")
                print(f"{task} {size}: ready in {start:.1f} s, {got['ms'] / len(texts):.0f} ms per text, largest score gap to Python {gap:.4f}; {page.inner_text('#verdict')!r}", flush=True)
                if a.shots:
                    page.screenshot(path=a.shots / f"{task}-{size}.png", full_page=True)
                ctx.close()
        b.close()
    print("PROBLEMS" if problems else "no problems", *problems, sep="\n")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
