// The page's side of the model: a load button with progress, then score(texts).
function makeEngine(button, status, onReady) {
  const worker = new Worker("../shared/worker.js"), waiting = new Map();
  let next = 0;
  const mb = n => Math.round(n / 1e6);
  worker.onmessage = ({ data: d }) => {
    if (d.type === "progress") { button.style.setProperty("--done", `${100 * d.got / d.total}%`); button.textContent = `Downloading ${mb(d.got)} of ${mb(d.total)} MB`; }
    else if (d.type === "starting") button.textContent = "Starting the model";
    else if (d.type === "ready") { button.hidden = true; status.textContent = "The model is running on your device."; onReady(d.manifest); }
    else if (d.type === "scores") { waiting.get(d.id).resolve(d); waiting.delete(d.id); }
    else if (d.type === "error") {
      status.textContent = `Something went wrong: ${d.message}. Reload the page to try again.`;
      if (waiting.has(d.id)) { waiting.get(d.id).reject(new Error(d.message)); waiting.delete(d.id); }
      else { button.disabled = false; button.textContent = "Try again"; }
    }
  };
  button.addEventListener("click", () => { button.disabled = true; button.textContent = "Downloading"; worker.postMessage({ type: "load", base: new URL("model/", location.href).href }); });
  return { score: texts => new Promise((resolve, reject) => { waiting.set(++next, { resolve, reject }); worker.postMessage({ type: "score", id: next, texts }); }) };
}
