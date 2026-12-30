// Run the actual browser code against all MNIST test images or the ten embedded examples.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const zlib = require("node:zlib");
const crypto = require("node:crypto");
const assert = require("node:assert/strict");

const root = path.resolve(__dirname, "..");
for (const filename of [
  "single-weights.js",
  "bytes.js",
  "single-inference.js",
]) {
  vm.runInThisContext(
    fs.readFileSync(path.join(root, "demo", filename), "utf8"),
    { filename },
  );
}
const samples = process.argv.includes("--samples");
const data = samples
  ? bytes(bundle.samples)
  : zlib
      .gunzipSync(
        fs.readFileSync(path.join(root, "data/t10k-images-idx3-ubyte.gz")),
      )
      .subarray(16);
const count = samples ? 10 : 10000;
const audit = JSON.parse(
  fs.readFileSync(path.join(root, "results/single/test.json"), "utf8"),
);
const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
const results = {};
assert.equal(data.length, count * 784);
assert.deepEqual(
  Object.keys(bundle.models).sort(),
  audit.map((r) => r.name).sort(),
);
for (const r of audit) {
  const spec = bundle.models[r.name];
  const model = unpackNeuron(spec);
  assert.equal(model.bytes, r.bytes);
  assert.equal(model.correct, r.correct);
  assert.equal(model.ticks, r.ticks);
  assert.deepEqual(model.per_digit_recall, r.per_digit_recall);
  if (!model.order) {
    assert.equal(sha(bytes(spec.file)), r.sha256);
    assert.deepEqual(model.curve, r.correct_by_view);
  }
  const pred = new Uint8Array(count);
  const states = Buffer.alloc(count * 8);
  const values = [];
  const scenes = [];
  for (let i = 0; i < count; i++) {
    const image = data.subarray(i * 784, (i + 1) * 784);
    const run = runNeuron(image, model);
    const h = run.at(-1);
    pred[i] = readDigit(h, model);
    if (!model.order) {
      assert.ok(Number.isSafeInteger(h) && h >= 0 && h <= r.voltage_bound);
      states.writeBigInt64LE(BigInt(h), 8 * i);
      if (samples) {
        for (let k = 1; k <= run.length; k++) {
          const trace = replayView(image, model, k, run[k - 2] || 0);
          assert.equal(trace.at(-1).h, run[k - 1]);
        }
      }
    }
    if (samples) values.push(h);
    if (samples && model.side) {
      const scene = placeDigit(image, i % 9);
      scenes.push([
        searchScene(scene, model, false),
        searchScene(scene, model, true),
      ]);
    }
  }
  if (samples) results[r.name] = { pred: [...pred], values, scenes };
  else {
    assert.equal(sha(pred), r.predictions_sha256);
    if (!model.order) assert.equal(sha(states), r.voltage_sha256);
    console.log(r.name + " passed on " + count + " images");
  }
}
if (samples) console.log(JSON.stringify({ images: [...data], results }));
