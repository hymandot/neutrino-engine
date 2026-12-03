"use strict";

const byId = (id) => document.getElementById(id);
const state = { offset: 0, steps: [], epochs: [], paused: false };
const colors = { train: "#087e73", validation: "#ae4b20", grid: "#dbe5ec", muted: "#4c6171" };
const format = (value) => Number.isFinite(value) ? Number(value.toPrecision(4)).toLocaleString() : "—";
const percent = (value) => Number.isFinite(value) ? `${(100 * value).toFixed(1)}%` : "—";
const charts = [
  { canvas: byId("loss-chart"), key: "loss", formatter: format },
  { canvas: byId("accuracy-chart"), key: "accuracy", formatter: percent },
  { canvas: byId("gradient-chart"), key: "gradient_norm", formatter: format },
];

function smooth(points, size) {
  let sum = 0;
  return points.map((point, index) => {
    sum += point.value;
    if (index >= size) sum -= points[index - size].value;
    return { step: point.step, value: sum / Math.min(size, index + 1) };
  });
}

function points(events, readValue, minimum) {
  return events.filter((event) => event.step >= minimum && Number.isFinite(readValue(event)))
    .map((event) => ({ step: event.step, value: readValue(event) }));
}

function plot(chart) {
  const canvas = chart.canvas;
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  ctx.scale(ratio, ratio);
  const lastStep = state.steps.at(-1)?.step ?? state.epochs.at(-1)?.step ?? 0;
  const visible = Number(byId("range").value);
  const firstStep = visible ? Math.max(1, lastStep - visible + 1) : 0;
  const data = [
    { color: colors.train, points: smooth(points(state.steps, (event) => event[chart.key], firstStep), Number(byId("smoothing").value)) },
    { color: colors.validation, points: points(state.epochs, (event) => event.validation?.[chart.key], firstStep) },
  ];
  const all = data.flatMap((series) => series.points);
  ctx.font = "11px system-ui";
  ctx.fillStyle = colors.muted;
  if (!all.length) {
    ctx.textAlign = "center";
    ctx.fillText("Waiting for measurements", width / 2, height / 2);
    return;
  }
  const left = 50;
  const right = width - 17;
  const top = 14;
  const bottom = height - 25;
  const maxX = Math.max(firstStep + 1, lastStep);
  const highest = Math.max(...all.map((point) => point.value));
  const minY = 0;
  const maxY = chart.key === "accuracy" ? 1 : Math.max(1e-9, highest * 1.1);
  const x = (step) => left + (right - left) * (step - firstStep) / (maxX - firstStep);
  const y = (value) => bottom - (bottom - top) * (value - minY) / (maxY - minY);
  ctx.textAlign = "right";
  for (let tick = 0; tick < 5; tick += 1) {
    const value = minY + (maxY - minY) * tick / 4;
    ctx.strokeStyle = colors.grid;
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
    ctx.fillText(chart.formatter(value), left - 6, y(value) + 4);
  }
  ctx.textAlign = "center";
  for (let tick = 0; tick < 5; tick += 1) {
    const step = Math.round(firstStep + (maxX - firstStep) * tick / 4);
    if (tick && step === Math.round(firstStep + (maxX - firstStep) * (tick - 1) / 4)) continue;
    ctx.fillText(String(step), x(step), bottom + 17);
  }
  for (const series of data) {
    ctx.strokeStyle = series.color;
    ctx.fillStyle = series.color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    series.points.forEach((point, index) => {
      if (index === 0) ctx.moveTo(x(point.step), y(point.value));
      else ctx.lineTo(x(point.step), y(point.value));
    });
    ctx.stroke();
    if (series.points.length < 60) {
      for (const point of series.points) {
        ctx.beginPath();
        ctx.arc(x(point.step), y(point.value), 2.4, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }
  if (chart.pointer !== undefined && chart.pointer >= left && chart.pointer <= right) {
    const best = all.reduce((nearest, point) => Math.abs(x(point.step) - chart.pointer) < Math.abs(x(nearest.step) - chart.pointer) ? point : nearest);
    const label = `Step ${best.step} · ${chart.formatter(best.value)}`;
    const labelWidth = ctx.measureText(label).width + 14;
    const labelX = Math.min(Math.max(x(best.step) - labelWidth / 2, 0), width - labelWidth);
    ctx.strokeStyle = colors.muted;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x(best.step), top);
    ctx.lineTo(x(best.step), bottom);
    ctx.stroke();
    ctx.fillStyle = "#172538";
    ctx.fillRect(labelX, 1, labelWidth, 21);
    ctx.fillStyle = "white";
    ctx.fillText(label, labelX + labelWidth / 2, 15);
  }
}

function draw() {
  charts.forEach(plot);
}

function render() {
  const step = state.steps.at(-1);
  const epoch = state.epochs.at(-1);
  byId("loss-value").textContent = format(step?.loss ?? epoch?.train?.loss);
  byId("accuracy-value").textContent = percent(step?.accuracy ?? epoch?.train?.accuracy);
  byId("gradient-value").textContent = format(step?.gradient_norm);
  byId("step-value").textContent = format(step?.step ?? epoch?.step);
  byId("progress-label").textContent = step ? `Epoch ${step.epoch}` : epoch ? `Epoch ${epoch.epoch} complete` : "Waiting for training";
  byId("batch-label").textContent = step ? `Batch ${step.batch} of ${step.batches}` : "";
  byId("progress-bar").value = step ? step.batch / step.batches : epoch ? 1 : 0;
  const rows = state.epochs.slice(-20).reverse().map((entry) => {
    const row = document.createElement("tr");
    for (const value of [
      entry.epoch, entry.step, format(entry.train?.loss), percent(entry.train?.accuracy),
      format(entry.validation?.loss), percent(entry.validation?.accuracy),
    ]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  });
  if (!rows.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 6;
    cell.textContent = "No completed epochs yet.";
    row.append(cell);
    rows.push(row);
  }
  byId("history").replaceChildren(...rows);
  draw();
}

function status(label, indicator) {
  byId("status").textContent = label;
  byId("status").dataset.state = indicator;
}

async function poll() {
  if (!state.paused) {
    try {
      const response = await fetch(`/api/events?offset=${state.offset}`);
      if (!response.ok) throw new Error("Training data unavailable");
      const update = await response.json();
      if (update.reset) {
        state.steps = [];
        state.epochs = [];
      }
      state.offset = update.offset;
      for (const entry of update.events) {
        if (entry.kind === "step") state.steps.push(entry);
        if (entry.kind === "epoch") state.epochs.push(entry);
      }
      state.steps = state.steps.slice(-10000);
      state.epochs = state.epochs.slice(-2000);
      if (update.reset || update.events.length) render();
      if (!state.paused) status(state.steps.length || state.epochs.length ? "Following log" : "Waiting for training", "live");
    } catch {
      if (!state.paused) status("Reconnecting", "error");
    }
  }
  window.setTimeout(poll, 1200);
}

for (const chart of charts) {
  chart.canvas.addEventListener("pointermove", (event) => {
    chart.pointer = event.offsetX;
    plot(chart);
  });
  chart.canvas.addEventListener("pointerleave", () => {
    chart.pointer = undefined;
    plot(chart);
  });
}
byId("range").addEventListener("change", draw);
byId("smoothing").addEventListener("input", (event) => {
  byId("smoothing-value").textContent = event.target.value;
  draw();
});
byId("pause").addEventListener("click", (event) => {
  state.paused = !state.paused;
  event.target.setAttribute("aria-pressed", String(state.paused));
  event.target.textContent = state.paused ? "Resume updates" : "Pause updates";
  status(state.paused ? "Paused" : "Connecting", state.paused ? "paused" : "");
});
window.addEventListener("resize", draw);
render();
poll();
