const form = document.querySelector("#predict-form");
const textArea = document.querySelector("#text");
const statusNode = document.querySelector("#status");
const emptyNode = document.querySelector("#result-empty");
const resultNode = document.querySelector("#result");
let examples = [];

function setStatus(message, kind = "") {
  statusNode.textContent = message;
  statusNode.className = `status ${kind}`.trim();
}

async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`);
  return body;
}

async function loadModel() {
  try {
    const health = await api("/health");
    if (!health.model_loaded) {
      setStatus("Model not trained. Run: python -m src.train --train-size 6000 --test-size 2000", "bad");
      return;
    }
    const info = await api("/model");
    document.querySelector("#model-name").textContent = info.best_model || "—";
    document.querySelector("#model-accuracy").textContent = info.metrics?.accuracy ? `${(info.metrics.accuracy * 100).toFixed(1)}%` : "—";
    document.querySelector("#model-f1").textContent = info.metrics?.macro_f1?.toFixed(3) || "—";
    document.querySelector("#model-top3").textContent = info.metrics?.top_3_accuracy ? `${(info.metrics.top_3_accuracy * 100).toFixed(1)}%` : "—";
    setStatus("API connected · model ready", "ok");
    const exampleData = await api("/examples");
    examples = exampleData.examples || [];
    document.querySelectorAll("[data-example]").forEach((button) => {
      const index = Number(button.dataset.example);
      button.hidden = !examples[index];
    });
  } catch (error) {
    setStatus(`Backend unavailable: ${error.message}. Start it with: uvicorn src.api:app --reload`, "bad");
  }
}

function render(result) {
  emptyNode.hidden = true;
  resultNode.hidden = false;
  document.querySelector("#result-label").textContent = result.label_name;
  document.querySelector("#result-meta").textContent = `${result.topic_group} · ${(result.confidence * 100).toFixed(1)}% confidence`;
  document.querySelector("#bars").innerHTML = result.top_k.map((item) => `
    <div class="bar-row">
      <span>${item.label_name}</span><span class="bar-value">${(item.probability * 100).toFixed(1)}%</span>
      <div class="bar-track"><span class="bar-fill" style="width:${Math.max(2, item.probability * 100)}%"></span></div>
    </div>`).join("");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = textArea.value.trim();
  if (!text) return;
  const button = form.querySelector(".primary");
  button.disabled = true;
  try {
    const result = await api("/predict", { method: "POST", body: JSON.stringify({ text, top_k: 4 }) });
    render(result);
    setStatus("Prediction generated", "ok");
  } catch (error) {
    setStatus(error.message, "bad");
  } finally {
    button.disabled = false;
  }
});

textArea.addEventListener("input", () => {
  document.querySelector("#char-count").textContent = `${textArea.value.length.toLocaleString()} characters`;
});

document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    textArea.value = examples[Number(button.dataset.example)] || "";
    textArea.dispatchEvent(new Event("input"));
    textArea.focus();
  });
});

loadModel();
