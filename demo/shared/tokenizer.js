// Byte-level BPE as used by SmolLM2, in plain JS. tests/test_tokenizer.py checks it against the original.
// The model's own file also splits digits one by one, but Transformers, used for training, leaves that out; so does this.
// data: {tokens: [string by id], merges: [[left, right], ...]}
function makeTokenizer(data) {
  const vocab = new Map(data.tokens.map((t, i) => [t, i]));
  const rank = new Map(data.merges.map((m, i) => [m[0] + " " + m[1], i]));
  const bytes = [];                       // byte -> printable character, as in GPT-2
  for (let b = 0, n = 0; b < 256; b++) {
    const ok = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
    bytes.push(String.fromCharCode(ok ? b : 256 + n++));
  }
  const enc = new TextEncoder(), cache = new Map();
  // GPT-2's split into words, numbers, punctuation and spaces.
  const SPLIT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  function bpe(word) {
    if (cache.has(word)) return cache.get(word);
    let parts = [...word];
    for (;;) {
      let best = Infinity, at = -1;
      for (let i = 0; i + 1 < parts.length; i++) {
        const r = rank.get(parts[i] + " " + parts[i + 1]);
        if (r !== undefined && r < best) { best = r; at = i; }
      }
      if (at < 0) break;
      const [a, b] = [parts[at], parts[at + 1]], next = [];
      for (let i = 0; i < parts.length; i++) {
        if (i + 1 < parts.length && parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++; } else next.push(parts[i]);
      }
      parts = next;
    }
    const ids = parts.map(p => vocab.get(p)).filter(i => i !== undefined);  // a few rare bytes have no token
    cache.set(word, ids);
    return ids;
  }
  return function encode(text, max) {
    const ids = [];
    for (const m of text.matchAll(SPLIT)) ids.push(...bpe(Array.from(enc.encode(m[0]), b => bytes[b]).join("")));
    return max ? ids.slice(0, max) : ids;
  };
}
if (typeof module !== "undefined") module.exports = makeTokenizer;
