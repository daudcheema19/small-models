// Runs the model away from the page, so typing and scrolling stay smooth. Nothing leaves the browser.
importScripts("ort.wasm.min.js", "tokenizer.js");
ort.env.wasm.wasmPaths = new URL("./", self.location.href).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
let session, encode, maxLen;

async function fetchPart(url, onBytes) {
  // Kept in the browser's cache storage, so a second visit does not download it again.
  const cache = self.caches ? await caches.open("small-models-v1").catch(() => null) : null;
  let r = cache && await cache.match(url);
  if (r) { const b = await r.arrayBuffer(); onBytes(b.byteLength); return b; }
  r = await fetch(url);
  if (!r.ok) throw new Error(`could not download ${url} (${r.status})`);
  const reader = r.body.getReader(), pieces = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    pieces.push(value); size += value.length; onBytes(value.length);
  }
  const all = new Uint8Array(size);
  let at = 0;
  for (const p of pieces) { all.set(p, at); at += p.length; }
  if (cache) await cache.put(url, new Response(all.slice().buffer)).catch(() => {});
  return all.buffer;
}

async function load(base) {
  const m = await (await fetch(base + "manifest.json")).json();
  maxLen = m.max_len;
  const model = new Uint8Array(m.bytes);
  let at = 0, got = 0;
  for (const p of m.parts) {
    // The hash in the address means a new model is never mixed with old cached parts.
    const b = new Uint8Array(await fetchPart(`${base}${p.file}?v=${p.sha256.slice(0, 12)}`, n => { got += n; postMessage({ type: "progress", got, total: m.bytes }); }));
    if (b.length !== p.bytes) throw new Error("the download was cut short");
    model.set(b, at); at += b.length;
  }
  postMessage({ type: "starting" });
  encode = makeTokenizer(await (await fetch("tokenizer.json")).json());
  session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  postMessage({ type: "ready", manifest: m });
}

async function score(id, texts) {
  const out = [], t = performance.now();
  for (const text of texts) {
    const ids = encode(text, maxLen);
    const input = new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
    const r = await session.run({ ids: input });
    out.push(Array.from(r.scores.data));
    input.dispose?.();
  }
  postMessage({ type: "scores", id, scores: out, ms: performance.now() - t });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data.base);
    else await score(data.id, data.texts);
  } catch (e) { postMessage({ type: "error", id: data.id, message: String(e && e.message || e) }); }
};
