"use strict";
const descriptions = {
  scan: [
    "One set of weights, many views",
    "Each view shifts or slants the input, then presents it in ten different arrangements. A stronger response resets the voltage to zero. The time since the last reset gives the digit. Move the time slider to stop the same neuron earlier.",
  ],
  switch: [
    "784 switches, 98 bytes of learned data",
    "The clock follows the same schedule. A contact either adds the pixel value or ignores it. The 784 on/off choices fit in 98 bytes, plus 16 bytes for the file header. Moving the slider changes how many views the neuron sees.",
  ],
  reset: [
    "Nine updates, one running count",
    "The clock rearranges the raw pixels between updates. Each weighted input is multiplied by ten and increased by one. A negative voltage clips to zero. Each surviving tick adds one to the last digit, so the final digit counts ticks since the last reset.",
  ],
  instant: [
    "One activation on 784 raw pixels",
    "The neuron takes one weighted sum, adds its bias and applies a scaled tanh. The ten intervals were assigned to digits using validation data. All predictions use this same ordering.",
  ],
};

let model,
  image,
  states = [],
  trace = [],
  timer = null;
const fmt = (x) => x.toLocaleString("en-US");
const percent = (x) => (100 * x).toFixed(2) + "%";
const view = () => Number($("time").value);
const pad = createPad(bytes(bundle.samples), update);

function stop() {
  if (timer !== null) cancelAnimationFrame(timer);
  timer = null;
  $("play").textContent = "Replay";
}
function play() {
  if (timer !== null) {
    stop();
    return;
  }
  const start = performance.now();
  $("play").textContent = "Pause";
  function step(now) {
    const k = Math.min(
      model.views,
      1 + Math.floor(Math.max(now - start, 0) / 24),
    );
    if (k !== view()) {
      $("time").value = k;
      showView();
    }
    if (k < model.views) timer = requestAnimationFrame(step);
    else stop();
  }
  timer = requestAnimationFrame(step);
}

function select() {
  const key = $("variant").value;
  model = unpackNeuron(bundle.models[key]);
  const [title, detail] = descriptions[key];
  $("name").textContent = title;
  $("detail").textContent = detail;
  $("budget").hidden = $("history").hidden = !model.side;
  $("fixed").hidden = !!model.side;
  $("location").hidden = !model.side;
  $("temporal").hidden = !!model.order;
  $("time").max = model.views;
  $("time").value = model.views;
  $("bytes").textContent = fmt(model.bytes) + " B";
  $("weightTitle").textContent = model.binary ? "784 switches" : "784 weights";
  $("stimulusTitle").textContent = model.order
    ? "Raw pixels"
    : "Pixels at the contacts";
  $("staticInfo").textContent = model.order
    ? "The rounded position selects a digit in the fixed order above."
    : "Each box shows the running count after a tick. Rust marks a reset.";
  $("testInfo").textContent =
    "At full duration, this model reads " +
    fmt(model.correct) +
    " of " +
    fmt(model.count) +
    " official MNIST test images correctly. Each image is evaluated independently.";
  $("recall").replaceChildren(
    ...model.per_digit_recall.map((v, i) => {
      const row = document.createElement("div");
      const label = document.createElement("b");
      label.textContent = i;
      row.append(label, (v * 100).toFixed(1) + "%");
      return row;
    }),
  );
  renderMap("weights", model.weight);
  update(pad.image);
}

function update(x) {
  stop();
  image = x ? Uint8Array.from(x, (p) => Math.round(255 * p)) : null;
  states = image ? runNeuron(image, model) : [];
  $("play").disabled = !image;
  updateScene();
  showView();
}

function showView() {
  const k = view();
  const h = states[k - 1];
  const width = 2 * model.side ** 2 || 1;
  const ticks = model.side ? width * 10 * k : model.ticks;
  const answer = image ? readDigit(h, model) : "–";
  $("guess").textContent = answer;
  $("number").textContent = !image ? "–" : model.order ? showAnalog(h) : fmt(h);
  $("accuracy").textContent = percent(
    (model.curve ? model.curve[k - 1] : model.correct) / model.count,
  );
  $("ticks").textContent = fmt(ticks);
  $("view").textContent = "View " + k + " of " + model.views;
  $("time").setAttribute(
    "aria-valuetext",
    k + " views, " + fmt(ticks) + " ticks",
  );
  const info = $("decode");
  $("revisions").hidden = !image || !model.side;
  $("jump").hidden = !image || !model.side;

  if (!image) info.textContent = "Draw on the pad or choose a sample to start.";
  else if (model.order) {
    info.textContent =
      "The voltage rounds to position " +
      Math.round(h) +
      ", which represents digit " +
      answer +
      ".";
  } else if (model.side) {
    const n = Math.floor((h % model.gain) / width);
    const winner = k - Math.floor(n / 10);
    $("jump").textContent = "Last reset · view " + winner;
    $("jump").dataset.view = winner;
    $("jump").disabled = k === winner;
    const guesses = states
      .slice(0, k)
      .map((value) => readDigit(value, model))
      .filter((d, i, s) => !i || s[i - 1] !== d);
    $("steps").textContent =
      (guesses.length > 4 ? "… " : "") + guesses.slice(-4).join(" → ");
    $("steps").title = guesses.join(" → ");
    const quotient = fmt(Math.floor(h / width));
    const digit = document.createElement("strong");
    digit.textContent = quotient.slice(-1);
    info.replaceChildren(
      "Divide by " +
        width +
        " and drop the fraction. The last digit of " +
        quotient.slice(0, -1),
      digit,
      " gives the answer.",
    );
  } else {
    info.textContent =
      (answer === 9
        ? "No reset. "
        : "Last reset at tick " + (9 - answer) + ". ") +
      "The last digit is " +
      answer +
      ".";
  }
  const initial = states[k - 2] || 0;
  trace = !image || model.order ? [] : replayView(image, model, k, initial);
  if (trace.length && trace[trace.length - 1].h !== h)
    throw new Error("Clock replay mismatch");
  if (model.side) {
    $("early").textContent = "1 view · " + fmt(width * 10) + " ticks";
    $("late").textContent =
      model.views + " views · " + fmt(model.ticks) + " ticks";
    drawCurve();
  } else {
    const cells = model.order
      ? [...model.order]
      : Array.from({ length: 9 }, (_, i) => (trace[i] ? trace[i].h % 10 : "–"));
    $("slots").replaceChildren(
      ...cells.map((v, i) => {
        const cell = document.createElement("span");
        cell.textContent = v;
        if (image && (model.order ? Math.round(h) === i : i === 8))
          cell.className = "hit";
        else if (trace[i]?.h === 0) cell.className = "zero";
        return cell;
      }),
    );
  }
  $("chartTitle").textContent = model.side
    ? "Voltage during view " + k
    : "Voltage over nine ticks";
  $("tick").max = model.side ? width * 10 : 9;
  $("tick").disabled = !trace.length;
  // Start at the final reset in the selected view, or the end if none.
  const last = trace.map((row) => row.h).lastIndexOf(0);
  $("tick").value = last < 0 ? $("tick").max : last + 1;
  inspect();
}

function showAnalog(h) {
  for (let precision = 4; precision < 11; precision++) {
    const text = h.toFixed(precision);
    if (Math.round(Number(text)) === Math.round(h)) return text;
  }
  return String(h);
}

function renderMap(id, values) {
  const ctx = $(id).getContext("2d");
  ctx.clearRect(0, 0, 28, 28);
  if (!values) return;
  const out = ctx.createImageData(28, 28);
  let max = 1e-9;
  for (const value of values) max = Math.max(max, Math.abs(value));
  values.forEach((v, i) => {
    const intensity = Math.pow(Math.abs(v) / max, 0.75);
    const color = v < 0 ? [182, 66, 18] : [0, 105, 74];
    for (let j = 0; j < 3; j++)
      out.data[4 * i + j] = 248 + (color[j] - 248) * intensity;
    out.data[4 * i + 3] = 255;
  });
  ctx.putImageData(out, 0, 0);
}

function inspect() {
  const j = Number($("tick").value) - 1;
  const tick = trace[j];
  $("at").textContent = tick ? j + 1 + " / " + trace.length : "–";
  if (!model.order) drawTrace(j);
  if (!image) {
    $("equation").textContent = "";
    renderMap("stimulus", null);
    renderMap("products", null);
    return;
  }
  let input = image,
    factor = 1 / 255;
  if (tick) {
    const before = j ? trace[j - 1].h : states[view() - 2] || 0;
    const delta = model.gain * tick.current + 1;
    const n = (view() - 1) * trace.length + j + 1;
    $("equation").textContent =
      "Tick " +
      fmt(n) +
      "  ·  max(0, " +
      fmt(before) +
      (delta < 0 ? " − " : " + ") +
      fmt(Math.abs(delta)) +
      ") = " +
      fmt(tick.h);
    input = Uint8Array.from(
      model.positions.subarray(tick.base, tick.base + 784),
      (p) => image[tick.shift ? tick.shift[p] : p],
    );
    factor = model.side && tick.current < 0 ? -1 : 1;
  }
  renderMap("stimulus", input);
  renderMap(
    "products",
    Float64Array.from(input, (x, i) => factor * x * model.weight[i]),
  );
}

function chart(id) {
  const canvas = $(id),
    ctx = canvas.getContext("2d");
  const w = canvas.offsetWidth || 840,
    h = canvas.offsetHeight || 130;
  canvas.width = Math.round(w * 2);
  canvas.height = Math.round(h * 2);
  ctx.scale(2, 2);
  ctx.lineWidth = 1.65;
  ctx.lineJoin = "round";
  return { ctx, w, h };
}
function drawTrace(j) {
  const { ctx, w, h } = chart("trace");
  if (!trace.length) return;
  const peak = Math.max(1, ...trace.map((row) => row.h));
  const x = (i) => 10 + ((w - 20) * i) / (trace.length - 1);
  const y = (i) => h - 11 - ((h - 22) * trace[i].h) / peak;
  ctx.strokeStyle = "#cedacf";
  ctx.beginPath();
  ctx.moveTo(10, h - 11);
  ctx.lineTo(w - 10, h - 11);
  ctx.stroke();
  ctx.strokeStyle = "#007754";
  ctx.beginPath();
  trace.forEach((_, i) => ctx.lineTo(x(i), y(i)));
  ctx.stroke();
  trace.forEach((row, i) => {
    if (row.h === 0 || i === j) {
      ctx.fillStyle = row.h === 0 ? "#bb5221" : "#007754";
      ctx.beginPath();
      ctx.arc(x(i), y(i), i === j ? 4 : 2.75, 0, 2 * Math.PI);
      ctx.fill();
    }
  });
  ctx.strokeStyle = "#182220";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x(j), 4);
  ctx.lineTo(x(j), h - 4);
  ctx.stroke();
}
function drawCurve() {
  const { ctx, w, h } = chart("curve");
  const curve = model.curve.map((n) => (100 * n) / model.count);
  const lo = Math.floor(Math.min(...curve) / 5) * 5;
  const x = (i) => 42 + ((w - 56) * Math.log(1 + i)) / Math.log(curve.length);
  const y = (v) => 12 + ((h - 26) * (100 - v)) / (100 - lo);
  ctx.font = "11px monospace";
  for (let value = lo; value <= 100; value += 5) {
    ctx.fillStyle = "#485950";
    ctx.fillText(value + "%", 5, y(value) + 3);
    ctx.strokeStyle = "#d8e2d8";
    ctx.beginPath();
    ctx.moveTo(40, y(value));
    ctx.lineTo(w - 10, y(value));
    ctx.stroke();
  }
  ctx.strokeStyle = "#007754";
  ctx.beginPath();
  curve.forEach((v, i) => ctx.lineTo(x(i), y(v)));
  ctx.stroke();
  const i = view() - 1;
  ctx.fillStyle = "#182220";
  ctx.beginPath();
  ctx.arc(x(i), y(curve[i]), 4, 0, 2 * Math.PI);
  ctx.fill();
  $("trend").textContent =
    "The scan starts at " +
    curve[0].toFixed(2) +
    "% and ends at " +
    curve[curve.length - 1].toFixed(2) +
    "%. The dot marks view " +
    view() +
    " on a logarithmic scale.";
}

$("time").oninput = () => {
  stop();
  showView();
};
$("tick").oninput = () => {
  stop();
  inspect();
};
$("play").onclick = play;
$("jump").onclick = () => {
  stop();
  $("time").value = $("jump").dataset.view;
  showView();
};
$("variant").onchange = select;
$("trace").onclick = (event) => {
  if (!trace.length) return;
  stop();
  const r = $("trace").getBoundingClientRect();
  $("tick").value =
    1 +
    Math.round(
      ((event.clientX - r.left - 10) / (r.width - 20)) * (trace.length - 1),
    );
  inspect();
};
$("inside").ontoggle = () => {
  if ($("inside").open && model) inspect();
};
$("benchmark").ontoggle = () => {
  if ($("benchmark").open && model?.side) drawCurve();
};
window.addEventListener("resize", () => {
  if (model?.side) drawCurve();
  if (!model?.order) drawTrace(Number($("tick").value) - 1);
});
let placement = 4;
const regions = [
  "top left",
  "top center",
  "top right",
  "middle left",
  "center",
  "middle right",
  "bottom left",
  "bottom center",
  "bottom right",
];
for (let i = 0; i < 9; i++) {
  const button = document.createElement("button");
  button.setAttribute("aria-label", "Place at " + regions[i]);
  button.textContent = ["↖", "↑", "↗", "←", "·", "→", "↙", "↓", "↘"][i];
  button.onclick = () => {
    placement = i;
    updateScene();
  };
  $("positions").appendChild(button);
}
function updateScene() {
  if (!model?.side || !$("location").open) return;
  const ctx = $("scene").getContext("2d");
  ctx.clearRect(0, 0, 44, 44);
  $("box").hidden = !image;
  for (let i = 0; i < 9; i++)
    $("positions").children[i].setAttribute(
      "aria-pressed",
      String(placement === i),
    );
  const full = $("duration").value === "full";
  const score = model.sceneScores?.[full ? 1 : 0];
  const ticks =
    9 *
    20 *
    model.side ** 2 *
    (full ? model.views : (2 * model.sx + 1) * (2 * model.sy + 1));
  $("joint").textContent =
    fmt(ticks) +
    " ticks" +
    (score
      ? " · " +
        percent(score / model.count) +
        " correct on both tasks in the synthetic test."
      : ".");
  if (!image) {
    $("located").textContent = "–";
    $("sceneState").textContent = "Choose a sample or draw a digit.";
    return;
  }
  const scene = placeDigit(image, placement);
  const data = ctx.createImageData(44, 44);
  scene.forEach((v, i) => data.data.set([151, 246, 203, v], 4 * i));
  ctx.putImageData(data, 0, 0);
  const result = searchScene(scene, model, full);
  $("located").textContent = result.digit + " · " + regions[result.position];
  $("box").style.left = (100 * (result.position % 3) * 8) / 44 + "%";
  $("box").style.top = (100 * Math.floor(result.position / 3) * 8) / 44 + "%";
  $("sceneState").textContent = "Final voltage  " + fmt(result.h);
}
$("location").ontoggle = updateScene;
$("duration").onchange = updateScene;
select();
$("samples").children[5].click();
