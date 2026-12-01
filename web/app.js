"use strict";

const $ = id => document.getElementById(id);
const form = $("scenario");
const submit = $("submit");
const hours = Array.from({length: 24}, (_, hour) => [hour, hourLabel(hour)]);
let overview;
let activePreset;
let latest;

function hourLabel(hour) {
  return String(hour).padStart(2, "0") + ":00";
}

function addField(group, name, title, options) {
  const label = document.createElement("label");
  label.append(title);
  const control = document.createElement(options ? "select" : "input");
  control.name = name;
  if (options) {
    for (const [value, text] of options) control.add(new Option(text, value));
  } else {
    Object.assign(control, {type: "number", min: "0", max: "1", step: "any", required: true});
  }
  label.append(control);
  $(group).append(label);
}

const indexed = (labels, start = 0) => labels.map((label, index) => [index + start, label]);

addField("calendar", "yr", "Year", [[0, "2011"], [1, "2012"]]);
addField("calendar", "hr", "Hour", hours);
addField("calendar", "mnth", "Month", indexed(
  ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1));
addField("calendar", "season", "Dataset season", indexed(["Winter", "Spring", "Summer", "Fall"], 1));
addField("calendar", "weekday", "Day of week", indexed(
  ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]));
addField("calendar", "holiday", "Public holiday", [[0, "No"], [1, "Yes"]]);
addField("weather", "weathersit", "Weather condition", indexed(
  ["Clear / partly cloudy", "Mist / cloudy", "Light rain or snow", "Severe weather"], 1));
addField("weather", "temp", "Temperature");
addField("weather", "atemp", "Feels-like temperature");
addField("weather", "hum", "Humidity");
addField("weather", "windspeed", "Wind speed");

function navigate() {
  const page = location.hash === "#evaluation" ? "evaluation" : "predict";
  for (const id of ["predict", "evaluation"]) $(id).hidden = id !== page;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (page === "predict") drawChart();
}

function status(message = "") {
  $("status").textContent = message;
  $("status").hidden = !message;
}

function setPreset(key) {
  activePreset = key;
  for (const button of $("presets").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.preset === key));
  }
}

function clearResult(message) {
  latest = undefined;
  $("prediction").textContent = "—";
  $("context").textContent = message;
  $("actual").hidden = true;
  $("chart-values").hidden = true;
  drawChart();
}

async function runPrediction() {
  if (!overview || submit.disabled || !form.reportValidity()) return;
  const values = Object.fromEntries(
    [...new FormData(form)].map(([key, value]) => [key, Number(value)]));
  const preset = overview.presets[activePreset];
  submit.disabled = true;
  form.querySelectorAll("fieldset").forEach(field => { field.disabled = true; });
  $("presets").querySelectorAll("button").forEach(button => { button.disabled = true; });
  status();
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(values),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    latest = {...result, hour: values.hr};
    $("prediction").textContent = Math.round(result.prediction).toLocaleString("en-US");
    $("context").textContent = hourLabel(values.hr) + " · " +
      (result.workingday ? "Working day" : "Non-working day");
    $("actual").hidden = !preset;
    if (preset) $("actual").textContent =
      "Actual on " + preset.timestamp.slice(0, 10) + " · " + preset.actual + " rentals";
    $("chart-values").hidden = false;
    $("hourly-values").replaceChildren(...result.hourly.map((value, hour) => {
      const item = document.createElement("span");
      item.textContent = hourLabel(hour) + " · " + Math.round(value);
      return item;
    }));
    drawChart();
  } catch (error) {
    clearResult("Run the prediction again to see the estimate.");
    status(error.message || "The prediction could not be loaded.");
  } finally {
    submit.disabled = false;
    form.querySelectorAll("fieldset").forEach(field => { field.disabled = false; });
    $("presets").querySelectorAll("button").forEach(button => { button.disabled = false; });
  }
}

function choosePreset(key) {
  for (const [name, value] of Object.entries(overview.presets[key].inputs)) {
    form.elements.namedItem(name).value = value;
  }
  setPreset(key);
  runPrediction();
}

function drawChart() {
  const canvas = $("chart");
  const width = canvas.clientWidth;
  if (!width) return;
  const height = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  if (!latest) return;

  const context = canvas.getContext("2d");
  context.scale(scale, scale);
  context.font = "11px system-ui";
  const left = 32;
  const bottom = height - 24;
  const top = 10;
  const bucket = (width - left - 4) / 24;
  const maximum = Math.max(100, Math.ceil(Math.max(...latest.hourly) / 100) * 100);
  context.fillStyle = "#50635a";
  context.strokeStyle = "#dce6da";
  for (const value of [0, maximum / 2, maximum]) {
    const y = bottom - (bottom - top) * value / maximum;
    context.fillText(String(value), 1, y + 3);
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(width, y);
    context.stroke();
  }
  latest.hourly.forEach((value, hour) => {
    const bar = (bottom - top) * value / maximum;
    const x = left + hour * bucket;
    context.fillStyle = hour === latest.hour ? "#183e32" : "#83b56b";
    context.fillRect(x + 1, bottom - bar, Math.max(1, bucket - 3), bar);
    if ([0, 6, 12, 18].includes(hour)) {
      context.fillStyle = "#50635a";
      context.fillText(hourLabel(hour), x, height - 5);
    }
  });
}

function renderEvaluation({summary, comparison}) {
  $("period").textContent = summary.test_period.map(value => value.slice(0, 10)).join(" to ");
  for (const [name, value, unit] of [
    ["Test RMSE", summary.test.RMSE.toFixed(1), "rentals per hour"],
    ["Test MAE", summary.test.MAE.toFixed(1), "rentals per hour"],
    ["Test R²", summary.test.R2.toFixed(2), "coefficient of determination"],
    ["Baseline test RMSE", summary.baseline_test.RMSE.toFixed(1), "rentals per hour"],
  ]) {
    const card = document.createElement("article");
    card.className = "card metric";
    const heading = document.createElement("h2");
    const number = document.createElement("strong");
    const caption = document.createElement("span");
    heading.textContent = name;
    number.textContent = value;
    caption.textContent = unit;
    card.append(heading, number, caption);
    $("metrics").append(card);
  }
  for (const row of comparison) {
    const line = $("comparison").insertRow();
    for (const value of [row.Model, row.val_RMSE_mean.toFixed(1), row.val_RMSE_std.toFixed(1)]) {
      line.insertCell().textContent = value;
    }
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  runPrediction();
});
form.addEventListener("input", () => {
  setPreset(undefined);
  clearResult("Inputs changed. Select Predict demand to update the estimate.");
});
$("presets").addEventListener("click", event => {
  if (overview && event.target.dataset.preset) choosePreset(event.target.dataset.preset);
});
window.addEventListener("hashchange", navigate);
new ResizeObserver(drawChart).observe($("chart"));

navigate();
fetch("/api/overview")
  .then(response => {
    if (!response.ok) throw new Error("Project data could not be loaded. Refresh to try again.");
    return response.json();
  })
  .then(data => {
    overview = data;
    renderEvaluation(data);
    submit.disabled = false;
    choosePreset("rush");
  })
  .catch(error => status(error.message));
