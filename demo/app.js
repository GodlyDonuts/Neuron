"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("ink");
const pen = canvas.getContext("2d", { willReadFrequently: true });
const models = Object.fromEntries(
  Object.entries(bundle.models).map(([k, v]) => [k, unpack(v)]),
);
const samples = bytes(bundle.samples);
const labels = {
  edges: "Edge pairs",
  compact: "Compact",
  linear: "Raw pixels",
};
const rows = Array.from({ length: 10 }, (_, digit) => {
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML =
    "<span>" +
    digit +
    '</span><div class="track"><div class="fill"></div></div><span class="value">–</span>';
  $("scores").appendChild(row);
  return row;
});

let key = "edges";
let selected = null,
  pointer = null;
let past = [];
let current = null;

function raster(image, size = 28, mini = false) {
  const source = document.createElement("canvas");
  source.width = source.height = 28;
  const ctx = source.getContext("2d");
  const data = ctx.createImageData(28, 28);
  const color = mini ? [24, 34, 32] : [151, 246, 203];
  for (let i = 0; i < 784; i++) {
    data.data.set(color, i * 4);
    data.data[4 * i + 3] = Math.round(255 * image[i]);
  }
  ctx.putImageData(data, 0, 0);
  if (size === 28) return source;
  const output = document.createElement("canvas");
  output.width = output.height = size;
  const scaled = output.getContext("2d");
  scaled.imageSmoothingEnabled = false;
  scaled.drawImage(source, 0, 0, size, size);
  return output;
}

function update(image) {
  current = image;
  const preview = $("preview").getContext("2d");
  preview.clearRect(0, 0, 28, 28);
  let probs = null,
    guess = -1;
  if (image) {
    preview.drawImage(raster(image), 0, 0);
    const scores = score(image, models[key]);
    const best = Math.max(...scores);
    guess = scores.indexOf(best);
    const exp = scores.map((s) => Math.exp(s - best));
    const sum = exp.reduce((a, b) => a + b, 0);
    probs = exp.map((x) => x / sum);
  }
  $("guide").hidden = !!image;
  $("guess").textContent = image ? String(guess) : "–";
  $("source").textContent =
    selected === null
      ? "Your drawing"
      : typeof selected === "number"
        ? "Training sample"
        : "Test #" + selected.index + " · Label " + selected.label;
  $("undo").disabled = !past.length;
  $("clear").disabled = !image;
  for (let i = 0; i < 10; i++) {
    const amount = probs ? 100 * probs[i] : 0;
    const value =
      amount < 0.05
        ? "<0.1%"
        : amount > 99.95
          ? ">99.9%"
          : amount.toFixed(1) + "%";
    rows[i].classList.toggle("winner", i === guess);
    rows[i].querySelector(".fill").style.width = amount + "%";
    rows[i].querySelector(".value").textContent = image ? value : "–";
    $("samples").children[i].setAttribute(
      "aria-pressed",
      String(selected === i),
    );
  }
}

function choose(name) {
  key = name;
  const model = models[key];
  const n = model.weight.length / 10;
  const detail = {
    edges:
      "Ten quadratic scores use " +
      n +
      " fixed edge measurements and their pairwise products.",
    compact:
      "One linear classifier reads " +
      n +
      " fixed edge measurements from a centered, deskewed digit.",
    linear:
      "Each of ten outputs reads all 784 pixels directly, with one weight per pixel and a bias.",
  };
  $("name").textContent = labels[key];
  $("detail").textContent = detail[key];
  $("accuracy").textContent = (model.correct / 100).toFixed(2) + "%";
  $("count").textContent = model.coefficients.toLocaleString("en-US");
  for (const btn of document.querySelectorAll("[data-key]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.key === key));
  }
  update(current);
}

function reset() {
  past = [];
  selected = null;
  pen.clearRect(0, 0, canvas.width, canvas.height);
  update(null);
}

// Scale the ink box to a 20-pixel maximum side, then center its mass.
// Example images already follow the MNIST convention and bypass this step.
const down = document.createElement("canvas");
down.width = down.height = 28;
const small = down.getContext("2d", { willReadFrequently: true });
small.imageSmoothingQuality = "high";
function normalizeSketch() {
  const w = canvas.width;
  const alpha = pen.getImageData(0, 0, w, w).data;
  let left = w,
    right = -1,
    top = w,
    bottom = -1,
    cx = 0,
    cy = 0,
    m = 0;
  for (let y = 0; y < w; y++)
    for (let x = 0; x < w; x++) {
      const p = alpha[4 * (y * w + x) + 3];
      if (!p) continue;
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
      cx += (x + 0.5) * p;
      cy += (y + 0.5) * p;
      m += p;
    }
  if (!m) return null;
  const scale = 20 / Math.max(right - left + 1, bottom - top + 1);
  small.clearRect(0, 0, 28, 28);
  small.drawImage(
    canvas,
    14.5 - (cx / m) * scale,
    14.5 - (cy / m) * scale,
    w * scale,
    w * scale,
  );
  const pixels = small.getImageData(0, 0, 28, 28).data;
  const image = new Float32Array(784);
  for (let i = 0; i < 784; i++) image[i] = pixels[4 * i + 3] / 255;
  return image;
}
function point(event) {
  const rect = canvas.getBoundingClientRect();
  return [
    ((event.clientX - rect.left) * canvas.width) / rect.width,
    ((event.clientY - rect.top) * canvas.height) / rect.height,
  ];
}
let last,
  pending = 0;
function stroke(end) {
  pen.beginPath();
  pen.moveTo(...last);
  pen.lineTo(...end);
  pen.strokeStyle = "#97f6cb";
  pen.lineWidth = canvas.width * 0.096;
  pen.lineCap = "round";
  pen.stroke();
  last = end;
  if (!pending)
    pending = requestAnimationFrame(() => {
      pending = 0;
      if (selected === null) update(normalizeSketch());
    });
}
canvas.addEventListener("pointerdown", (e) => {
  if (pointer !== null || e.button !== 0) return;
  if (selected !== null) reset();
  pointer = e.pointerId;
  canvas.setPointerCapture(pointer);
  past.push(pen.getImageData(0, 0, canvas.width, canvas.height));
  if (past.length > 20) past.shift();
  last = point(e);
  stroke(last);
});
canvas.addEventListener("pointermove", (e) => {
  if (e.pointerId === pointer) stroke(point(e));
});
canvas.addEventListener("lostpointercapture", (e) => {
  if (e.pointerId === pointer) pointer = null;
});
$("undo").addEventListener("click", () => {
  if (!past.length) return;
  pen.putImageData(past.pop(), 0, 0);
  update(normalizeSketch());
});
$("clear").addEventListener("click", reset);
for (const btn of document.querySelectorAll("[data-key]"))
  btn.addEventListener("click", () => choose(btn.dataset.key));
for (let i = 0; i < 10; i++) {
  const image = Float32Array.from(
    samples.subarray(i * 784, (i + 1) * 784),
    (p) => p / 255,
  );
  const button = document.createElement("button");
  button.setAttribute("aria-label", "Try sample " + i);
  button.appendChild(raster(image, 28, true));
  button.addEventListener("click", () => {
    reset();
    selected = i;
    pen.drawImage(raster(image, canvas.width), 0, 0);
    update(image);
  });
  $("samples").appendChild(button);
}
// These labels are for inspection only. score() receives just the image and model.
$("error-count").textContent =
  "Explore all " + bundle.errors.length + " edge-pair test errors";
for (const item of bundle.errors) {
  const image = Float32Array.from(bytes(item.image), (p) => p / 255);
  const button = document.createElement("button");
  button.setAttribute(
    "aria-label",
    "Test image " +
      item.index +
      ", labeled " +
      item.label +
      ", predicted " +
      item.guess,
  );
  button.append(raster(image, 28, true), item.label + " → " + item.guess);
  button.addEventListener("click", () => {
    reset();
    selected = item;
    pen.drawImage(raster(image, canvas.width), 0, 0);
    update(image);
    $("ink").scrollIntoView({ block: "center" });
  });
  $("cases").appendChild(button);
}
choose(key);
$("samples").children[3].click();
