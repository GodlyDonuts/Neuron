"use strict";

// The clock only knows the time and these eight constants. No image, label or
// activation enters the address generator.
function compileRoutes(model) {
  const { a, b, dx, dy, sx, sy, divisor, side } = model;
  const phases = side ? 10 : 9;
  const views = (2 * dx + 1) * (2 * dy + 1) * (2 * sx + 1) * (2 * sy + 1);
  const centerFirst = (i) => (i % 2 ? -(i + 1) / 2 : i / 2);
  const mod = (i) => ((i % 28) + 28) % 28;
  const nearest = (i) => Math.floor((i + Math.floor(divisor / 2)) / divisor);
  const positions = new Uint16Array(views * phases * 784);
  const poses = [];
  const base = new Uint16Array(phases * 784);
  for (let i = 0; i < 784; i++) {
    let u = i % 28,
      v = Math.floor(i / 28);
    for (let j = 0; j < phases; j++) {
      base[j * 784 + i] = 28 * v + u;
      u = (u + a * v) % 28;
      v = (v + b * u) % 28;
    }
  }
  for (let k = 0; k < views; k++) {
    let index = k;
    const [tiltX, tiltY, shiftX, shiftY] = [sx, sy, dx, dy].map((radius) => {
      const range = 2 * radius + 1;
      const value = centerFirst(index % range);
      index = Math.floor(index / range);
      return value;
    });
    poses.push({ tiltX, tiltY, shiftX, shiftY });
    for (let i = 0; i < base.length; i++) {
      const x = base[i] % 28,
        y = Math.floor(base[i] / 28);
      const u = mod(x + shiftX + nearest((y - 14) * tiltX));
      const v = mod(y + shiftY + nearest((u - 14) * tiltY));
      positions[k * base.length + i] = 28 * v + u;
    }
  }
  const offsets = [];
  const first = 1 + Math.floor(side / 2) - side;
  for (let i = 0; i < side * side; i++) {
    const ox = first + Math.floor(i / side),
      oy = first + (i % side);
    offsets.push(
      Uint16Array.from(
        { length: 784 },
        (_, j) => mod((j % 28) + ox) + 28 * mod(Math.floor(j / 28) + oy),
      ),
    );
  }
  return {
    positions,
    offsets,
    poses,
    views,
    gain: side ? 9 * 20 * side * side * views : 10,
  };
}

function unpackNeuron(data) {
  if (data.order) {
    return {
      ...data,
      weight: new Float32Array(bytes(data.weight).buffer),
      views: 1,
    };
  }
  const raw = bytes(data.file);
  const magic = String.fromCharCode(...raw.slice(0, 4));
  const binary = magic === "N1b1";
  if (binary ? raw.length !== 114 : magic !== "N1v1" || raw.length !== 800)
    throw new Error("Unrecognized neuron file");
  const [a, b, dx, dy, sx, sy, divisor, side] = raw.subarray(4, 12);
  const bias = new DataView(raw.buffer, raw.byteOffset).getInt32(12, true);
  const weight = binary
    ? Uint8Array.from(
        { length: 784 },
        (_, i) => (raw[16 + Math.floor(i / 8)] >> i % 8) & 1,
      )
    : side
      ? raw.subarray(16)
      : new Int8Array(raw.buffer, raw.byteOffset + 16, 784);
  const model = {
    ...data,
    a,
    b,
    dx,
    dy,
    sx,
    sy,
    divisor,
    side,
    bias,
    binary,
    weight,
  };
  return { ...model, ...compileRoutes(model) };
}

function readDigit(h, model) {
  if (model.order) return Number(model.order[Math.floor(h + 0.5)]);
  return Math.floor(h / (2 * model.side ** 2 || 1)) % 10;
}

// Exact fast path. A run of strictly negative increments clips just once,
// and a run of positive increments cannot clip. No sorting or argmax.
function runNeuron(image, model, start = 0, views = model.views) {
  const { weight, bias, positions, offsets, gain, side } = model;
  if (model.order) {
    let z = bias;
    for (let i = 0; i < 784; i++) z += weight[i] * (image[i] / 255);
    return [4.5 + model.amplitude * Math.tanh(z)];
  }
  const m = side * side;
  let input = image;
  if (m > 1) {
    input = new Uint16Array(784);
    for (const shift of offsets)
      for (let i = 0; i < 784; i++) input[i] += image[shift[i]];
  }
  const states = [];
  let h = start;
  const stop = side ? views * 7840 : positions.length;
  for (let j = 0; j < stop; j += 784) {
    let charge = side ? m : bias;
    for (let i = 0; i < 784; i++) charge += weight[i] * input[positions[j + i]];
    if (!side) h = Math.max(0, h + gain * charge + 1);
    else {
      h = Math.max(0, h - gain * charge + m);
      h += gain * charge + m;
      if ((j + 784) % 7840 === 0) states.push(h);
    }
  }
  if (!side) states.push(h);
  return states;
}

// Replay any one view with the physical stimulus at each tick. Everything
// recorded here is for the timeline, never fed back into the classifier.
function replayView(image, model, view, start) {
  const { weight, bias, positions, offsets, gain, side } = model;
  const trace = [];
  let h = start;
  const m = side * side;
  const ticks = side ? 20 * m : 9;
  for (let t = 0; t < ticks; t++) {
    const phase = side ? Math.floor(t / (2 * m)) : t;
    const base = ((view - 1) * 10 + phase) * 784;
    const sign = side && t % (2 * m) < m ? -1 : 1;
    const shift = side ? offsets[t % m] : null;
    let q = side ? 1 : bias;
    for (let i = 0; i < 784; i++) {
      const p = positions[base + i];
      q += weight[i] * image[shift ? shift[p] : p];
    }
    const current = sign * q;
    h = Math.max(0, h + gain * current + 1);
    trace.push({ current, h, base, shift });
  }
  return trace;
}

// Read all nine windows into the same state. The location passed to the
// scene builder never reaches the classifier.
function placeDigit(image, index) {
  const scene = new Uint8Array(44 * 44);
  const start = (index % 3) * 8 + Math.floor(index / 3) * 8 * 44;
  for (let row = 0; row < 28; row++)
    scene.set(image.subarray(row * 28, row * 28 + 28), start + 44 * row);
  return scene;
}
function searchScene(scene, model, full) {
  const views = full ? model.views : (2 * model.sx + 1) * (2 * model.sy + 1);
  const duration = 20 * model.side ** 2 * views;
  let h = 0;
  const image = new Uint8Array(784);
  for (let index = 0; index < 9; index++) {
    const start = (index % 3) * 8 + Math.floor(index / 3) * 8 * 44;
    for (let row = 0; row < 28; row++) {
      const j = start + 44 * row;
      image.set(scene.subarray(j, j + 28), row * 28);
    }
    h = runNeuron(image, model, h, views).at(-1);
  }
  return {
    h,
    digit: readDigit(h, model),
    position: 8 - Math.floor((h % model.gain) / duration),
  };
}
