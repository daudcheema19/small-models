// The same masking as dialect/mask.py, for the browser. tests/test_mask.py checks that both give the same output.
// Usage: const mask = makeMask(placesArray, maskWordsJson); mask(text)
function makeMask(places, words) {
  const PLACES = new Set(places), NATIONS = new Set(words.nations), MONEY = new Set(words.money), KEEP = new Set(words.keep);
  const L = "A-Za-z\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u017F";
  const TOKEN = new RegExp(
    "(?<link>(?:https?:\\/\\/|www\\.)\\S+|\\S+@\\S+|[@#][A-Za-z0-9_]+|[A-Za-z0-9-]+(?:\\.[A-Za-z0-9-]+)*\\.(?:com|org|net|co|uk|au|nz|ie|za|ca|us|edu|gov|info|biz)(?![\\p{L}\\p{N}_])(?:\\/\\S*)?)" +
    "|(?<num>[£$€₹]?\\s?[A-Za-z]{0,3}[0-9][A-Za-z0-9]*(?:[.,:/\\-][0-9][A-Za-z0-9]*)*%?)" +
    "|(?<word>[" + L + "]+(?:['’][" + L + "]+)*)|(?<space>\\s+)|(?<other>[\\s\\S])", "gu");
  const base = w => w.toLowerCase().replace(/['’]s$/, "");
  const isUpper = c => c !== c.toLowerCase(), isLower = c => c !== c.toUpperCase() || c === "ß";
  return function mask(text) {
    const toks = []; let start = true;
    for (const m of text.matchAll(TOKEN)) {
      const kind = Object.keys(m.groups).find(k => m.groups[k] !== undefined), t = m[0];
      toks.push([kind, t, start]);
      if (kind === "space") start = start || t.includes("\n");
      else if (kind === "other") start = ".!?:•|".includes(t) ? true : start;
      else start = false;
    }
    const lower = new Set(), inside = new Set();
    for (const [k, t] of toks) if (k === "word" && isLower(t[0])) lower.add(base(t));
    for (const [k, t, s] of toks) if (k === "word" && !s && isUpper(t[0]) && !lower.has(base(t))) inside.add(base(t));
    let out = "";
    for (let [kind, t, s] of toks) {
      if (kind === "link") t = "[LINK]";
      else if (kind === "num") t = (/\s/.test(t[0]) ? t[0] : "") + "[NUM]";
      else if (kind === "word") {
        const b = base(t);
        if (NATIONS.has(b)) t = "[NAME]";
        else if (MONEY.has(b)) t = "[MONEY]";
        else if (isUpper(t[0]) && !KEEP.has(t.toLowerCase()) &&
          (!s || (PLACES.has(b) && !lower.has(b)) || inside.has(b) || (t.length > 1 && t === t.toUpperCase()))) t = "[NAME]";
      } else if (kind === "other" && "£$€₹".includes(t)) t = "[MONEY]";
      out += t;
    }
    out = out.replace(/\[NAME\](?:[ \t]*[-–&,/.]?[ \t]*\[NAME\])+/g, "[NAME]");
    out = out.replace(/\[NUM\](?:[ \t]*[-–,/.]?[ \t]*\[NUM\])+/g, "[NUM]");
    return out.replace(/\s+/g, " ").trim();
  };
}
if (typeof module !== "undefined") module.exports = makeMask;
