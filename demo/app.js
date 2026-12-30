"use strict";
const models = Object.fromEntries(
  Object.entries(bundle.models).map(([k, v]) => [k, unpack(v)]),
);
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

const pad = createPad(bytes(bundle.samples), update);
function update(image) {
  let probs = null,
    guess = -1;
  if (image) {
    const scores = score(image, models[key]);
    const best = Math.max(...scores);
    guess = scores.indexOf(best);
    const exp = scores.map((s) => Math.exp(s - best));
    const sum = exp.reduce((a, b) => a + b, 0);
    probs = exp.map((x) => x / sum);
  }
  $("guess").textContent = image ? String(guess) : "–";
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
  update(pad.image);
}

for (const btn of document.querySelectorAll("[data-key]"))
  btn.addEventListener("click", () => choose(btn.dataset.key));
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
    pad.show(image, item);
    $("ink").scrollIntoView({ block: "center" });
  });
  $("cases").appendChild(button);
}
choose(key);
$("samples").children[3].click();
