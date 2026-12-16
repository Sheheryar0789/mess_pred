const byId = (id) => document.getElementById(id);
const form = byId("planner");
const meal = byId("meal");
const dish = byId("dish");
const quantity = byId("quantity");
const submit = byId("submit");
const dialog = document.querySelector("dialog");
const table = document.querySelector("table");
const storageKey = "messPlanHistory";
let metadata;
let request;
let historyRows = [];

function connection(text, state) {
  byId("status").textContent = text;
  byId("status").className = state;
}

async function checkHealth() {
  if (document.hidden || !metadata) return;
  try {
    const response = await fetch("/health", {
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) throw new Error();
    const health = await response.json();
    if (health.artifact_version !== metadata.artifact_version) {
      connection("Model updated", "offline");
      byId("error").textContent =
        "A new model is available. Refresh to load the latest menu and scores.";
      return;
    }
    connection("Model online", "online");
  } catch {
    connection("Offline", "offline");
  }
}

function updateMenu() {
  const dishes = metadata.options.dish.filter(
    (name) =>
      !metadata.dish_meals[name] || metadata.dish_meals[name] === meal.value,
  );
  dish.replaceChildren(...dishes.map((name) => new Option(name, name)));
  if (dishes.includes("Biryani")) dish.value = "Biryani";
}

function resetResult() {
  request?.abort();
  const custom = form.elements.mode.value === "shortage-risk";
  byId("batch").hidden = !custom;
  quantity.disabled = !custom;
  byId("action").textContent = custom
    ? "Check shortage risk"
    : "Predict quantity";
  byId("kind").textContent = custom
    ? "Planned quantity"
    : "Recommended quantity";
  byId("summary").textContent = "";
  byId("weight").textContent = "—";
  byId("probability").textContent = "—";
  byId("arc").style.strokeDasharray = "0 100";
  document.querySelector(".outcome").classList.remove("warning");
  byId("flag").textContent = "Ready to calculate";
  byId("explanation").textContent =
    "Submit the meal details to see the updated result.";
  byId("error").textContent = "";
  submit.disabled = false;
}

function showHistory() {
  const body = table.tBodies[0];
  body.replaceChildren();
  for (const row of historyRows) {
    const tr = body.insertRow();
    row.values.forEach((value, i) => {
      const cell = tr.insertCell();
      cell.dataset.label = table.tHead.rows[0].cells[i].textContent;
      cell.textContent = value;
    });
    if (row.warning) tr.lastElementChild.className = "high";
  }
  table.hidden = !historyRows.length;
  byId("empty").hidden = !table.hidden;
  byId("clear").disabled = table.hidden;
  try {
    sessionStorage.setItem(storageKey, JSON.stringify(historyRows));
  } catch {
    // The in-memory list remains usable when browser storage is restricted.
  }
}

function showResult(inputs, result, record) {
  const percent = Number((result.shortage_probability * 100).toFixed(2));
  const warning = result.shortage_flag;
  const day = byId("weekday").value;
  const mode = inputs.food_quantity ? "Planned" : "Recommended";
  byId("summary").textContent = inputs.dish + " · " + inputs.meal;
  byId("weight").textContent = result.food_quantity;
  byId("probability").textContent = percent + "%";
  byId("arc").style.strokeDasharray = percent + " 100";
  document.querySelector(".outcome").classList.toggle("warning", warning);
  byId("flag").textContent = warning
    ? "Shortage likely"
    : "No shortage predicted";
  byId("explanation").textContent = warning
    ? "The model flagged this batch. Check a larger quantity in 5 kg steps."
    : "Estimated risk is below the 50% warning threshold for this batch.";
  if (record) {
    historyRows.unshift({
      values: [
        inputs.dish,
        day,
        inputs.students_logged_in,
        mode,
        result.food_quantity + " kg",
        percent + "%",
      ],
      warning,
    });
    historyRows.length = Math.min(historyRows.length, 10);
    showHistory();
  }
}

async function predict(record = true) {
  resetResult();
  const controller = new AbortController();
  request = controller;
  const inputs = {
    students_logged_in: byId("students").valueAsNumber,
    weekday: byId("weekday").selectedIndex + 1,
    meal: meal.value,
    dish: dish.value,
  };
  if (!quantity.disabled) inputs.food_quantity = quantity.valueAsNumber;
  submit.disabled = true;
  byId("flag").textContent = "Calculating…";
  byId("explanation").textContent = "";
  try {
    const response = await fetch("/" + form.elements.mode.value, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(inputs),
      signal: controller.signal,
    });
    const data = await response.json();
    if (!response.ok)
      throw new Error(
        typeof data.detail === "string"
          ? data.detail
          : "Check the meal details and try again.",
      );
    showResult(inputs, data, record);
    connection("Model online", "online");
  } catch (error) {
    if (controller.signal.aborted) return;
    byId("flag").textContent = "Prediction unavailable";
    byId("error").textContent =
      error instanceof TypeError
        ? "Connection failed. Please retry."
        : error.message;
    if (error instanceof TypeError) connection("Offline", "offline");
  } finally {
    if (request === controller) submit.disabled = false;
  }
}

async function connect() {
  submit.disabled = true;
  try {
    const response = await fetch("/metadata");
    if (!response.ok) throw new Error();
    metadata = await response.json();
    updateMenu();
    const metrics = metadata.metrics;
    const classifier = metrics.classification.test;
    const entries = {
      "Model version": metadata.artifact_version,
      "Quantity model": metrics.regression.selected_model,
      "Mean absolute error": metrics.regression.test.mae_kg + " kg",
      "Shortage model": metrics.classification.selected_model,
      Accuracy: (classifier.accuracy * 100).toFixed(1) + "%",
      Recall: (classifier.recall * 100).toFixed(1) + "%",
      "F1 score": classifier.f1,
    };
    byId("metrics").replaceChildren();
    for (const [label, value] of Object.entries(entries)) {
      const term = document.createElement("dt");
      const detail = document.createElement("dd");
      term.textContent = label;
      detail.textContent = value;
      byId("metrics").append(term, detail);
    }
    connection("Model online", "online");
    byId("info").disabled = false;
    if (form.checkValidity()) await predict(false);
    else resetResult();
  } catch {
    connection("Offline", "offline");
    byId("flag").textContent = "Model unavailable";
    byId("error").textContent =
      "Cannot load model details. Check the server and retry.";
    byId("action").textContent = "Retry connection";
    submit.disabled = false;
    dish.disabled = true;
  }
}

form.addEventListener("input", (event) => {
  if (!metadata) return;
  if (event.target === meal) updateMenu();
  resetResult();
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (dish.disabled) {
    dish.disabled = false;
    connect();
  } else predict();
});
form.addEventListener("reset", () => {
  if (!metadata) return;
  queueMicrotask(() => {
    updateMenu();
    predict(false);
  });
});
byId("info").disabled = true;
byId("info").onclick = () => dialog.showModal();
byId("close").onclick = () => dialog.close();
byId("clear").onclick = () => {
  historyRows = [];
  showHistory();
};
try {
  historyRows = JSON.parse(sessionStorage.getItem(storageKey) || "[]");
} catch {
  historyRows = [];
}
showHistory();
connect();
setInterval(checkHealth, 30000);
