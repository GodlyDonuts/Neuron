"use strict";

let trace = [],
  rows,
  timer;
const slider = $("time");

function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Replay";
}

function showView() {
  const n = Number(slider.value);
  const h = trace[n - 1];
  const guesses = trace.slice(0, n).map((v) => v % 10);
  const changes = guesses.filter((d, i) => d !== guesses[i - 1]);
  $("progress").textContent = "View " + n + " / " + slider.max;
  $("updates").textContent = 10 * n - 1 + " updates";
  $("guess").textContent = h === undefined ? "–" : h % 10;
  $("state").textContent = h === undefined ? "–" : String(h).slice(0, -1);
  if (h !== undefined) {
    const digit = document.createElement("strong");
    digit.textContent = h % 10;
    $("state").appendChild(digit);
  }
  $("changes").textContent = changes.join(" → ");
  $("explanation").textContent =
    h === undefined
      ? "Try a sample or draw on the pad."
      : changes.length === 1
        ? "The prediction has stayed the same since the first view."
        : "The guess last changed at view " +
          (guesses.findLastIndex((d) => d !== h % 10) + 2) +
          ".";
  const canvas = $("trace"),
    ctx = canvas.getContext("2d");
  const dx = (canvas.width - 64) / (Number(slider.max) - 1);
  const y = (d) => 27 + (9 - d) * 21;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = "30px monospace";
  for (const d of [0, 3, 6, 9]) {
    ctx.fillStyle = "#606965";
    ctx.fillText(d, 1, y(d) + 10);
    ctx.fillStyle = "#d9ddd6";
    ctx.fillRect(42, y(d), canvas.width - 64, 2);
  }
  guesses.forEach((d, i) => {
    const x = 42 + dx * i;
    ctx.fillStyle = "#007754";
    if (i) {
      const prev = y(guesses[i - 1]);
      ctx.fillRect(x - dx, prev - 3, dx, 6);
      ctx.fillRect(
        x - 3,
        Math.min(prev, y(d)) - 3,
        6,
        Math.abs(y(d) - prev) + 6,
      );
    }
    ctx.beginPath();
    ctx.arc(x, y(d), i === n - 1 ? 12 : 6, 0, Math.PI * 2);
    ctx.fill();
  });
}

function classify(image) {
  stop();
  slider.value = slider.max;
  slider.disabled = $("play").disabled = !image;
  trace = image
    ? runPacked(
        Uint8Array.from(image, (p) => Math.round(p * 255)),
        rows,
      )
    : [];
  showView();
}

function select(views) {
  const spec = bundle.models[views];
  rows = compilePacked(bytes(spec.file));
  slider.max = views;
  $("accuracy").textContent = (spec.correct / 100).toFixed(2) + "%";
  for (const v of [50, 64])
    $("v" + v).setAttribute("aria-pressed", String(v === views));
  classify(pad.image);
}

const pad = createPad(bytes(bundle.samples), classify);
for (const v of [50, 64]) $("v" + v).onclick = () => select(v);
slider.oninput = () => {
  stop();
  showView();
};
$("play").onclick = () => {
  if (timer) return stop();
  slider.value = 1;
  showView();
  $("play").textContent = "Stop";
  timer = setInterval(() => {
    slider.stepUp();
    showView();
    if (slider.value === slider.max) stop();
  }, 105);
};
select(50);
$("samples").children[4].click();
