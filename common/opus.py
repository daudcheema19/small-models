"""Ask Claude Opus through the logged-in Claude Code CLI: no tools, no settings, no project files, no API key.

Each call has its own process and an empty working folder. Answers are appended to a JSONL file as they arrive, so a
stopped run carries on where it was. Speed includes the CLI's start-up time. Cost is worked out from list prices."""
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# USD per million tokens, Claude Opus 5.6, https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-25
PRICE = {"input": 4.0, "cache_write_5m": 5.0, "cache_write_1h": 8.0, "cache_read": 0.20, "output": 20.0}


def cost(u):
    w = u.get("cache_creation") or {}
    w1h = w.get("ephemeral_1h_input_tokens", 0)
    w5m = w.get("ephemeral_5m_input_tokens", u.get("cache_creation_input_tokens", 0) - w1h)
    return (u["input_tokens"] * PRICE["input"] + w5m * PRICE["cache_write_5m"] + w1h * PRICE["cache_write_1h"]
            + u.get("cache_read_input_tokens", 0) * PRICE["cache_read"] + u["output_tokens"] * PRICE["output"]) / 1e6


def ask(system, prompt, effort="low", timeout=180):
    cmd = ["claude", "-p", "--model", "opus", "--tools", "", "--setting-sources", "", "--strict-mcp-config",
           "--disable-slash-commands", "--no-session-persistence", "--output-format", "json", "--effort", effort,
           "--system-prompt", system]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE")) or k == "CLAUDE_CONFIG_DIR"}
    t = time.time()
    with tempfile.TemporaryDirectory() as cwd:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    try:
        o = json.loads(r.stdout)
    except json.JSONDecodeError:
        raise RuntimeError((r.stdout + r.stderr)[-500:])
    if o.get("is_error"):
        raise RuntimeError(str(o.get("result"))[:500])
    return {"answer": o["result"].strip(), "seconds": round(time.time() - t, 2), "api_seconds": o.get("duration_api_ms", 0) / 1000,
            "usage": o["usage"], "models": sorted(o.get("modelUsage", {})), "cost_usd": round(cost(o["usage"]), 6)}


def run(items, system, out, effort="low", workers=2, limit=None):
    """items: [(id, prompt)]. `limit` caps new calls. Stops at the first error, e.g. a usage limit."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [x for x in items if x[0] not in done][:limit]
    with ThreadPoolExecutor(workers) as ex, open(out, "a") as f:
        for i in range(0, len(todo), workers):
            chunk = todo[i:i + workers]
            for (id_, _), r in zip(chunk, ex.map(lambda x: ask(system, x[1], effort), chunk)):
                f.write(json.dumps({"id": id_, "effort": effort, **r}) + "\n")
                f.flush()
    return [json.loads(l) for l in out.read_text().splitlines()]
