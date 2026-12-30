"use strict";

// Generate the signed input weights from the shared 4-bit vector once.
// The browser retains the rows for drawing speed and the trace for replay.
function compilePacked(raw) {
  if (
    raw.length !== 420 ||
    String.fromCharCode(...raw.slice(0, 3)) !== "NS1" ||
    raw[3] !== 4 ||
    raw[27] & 224
  )
    throw new Error("Invalid 4-bit scan");
  const routing = compileRoutes({
    a: 20,
    b: 11,
    dx: 1,
    dy: 1,
    sx: 3,
    sy: 1,
    divisor: 5,
    side: 3,
  });
  const weight = Uint8Array.from(
    { length: 784 },
    (_, i) => (raw[28 + (i >> 1)] >> (4 * (i % 2))) & 15,
  );
  const rows = [];
  let previous;
  for (let v = 0; v < 189; v++) {
    if (!(raw[4 + (v >> 3)] & (1 << (v % 8)))) continue;
    for (let phase = 0; phase < 10; phase++) {
      const base = (10 * v + phase) * 784;
      const current = new Int16Array(784);
      for (const offset of routing.offsets) {
        for (let i = 0; i < 784; i++)
          current[offset[routing.positions[base + i]]] += weight[i];
      }
      if (previous) {
        for (let i = 0; i < 784; i++) previous[i] -= current[i];
        rows.push(previous);
      }
      previous = current;
    }
  }
  if (!rows.length) throw new Error("Empty scan");
  return rows;
}

function runPacked(x, rows) {
  const trace = [];
  let h = 0;
  for (let t = 0; t < rows.length; t++) {
    const row = rows[t];
    let delta = 0;
    for (let i = 0; i < 784; i++) delta += row[i] * x[i];
    h = Math.max(0, h + (rows.length + 1) * delta + 1);
    if ((t + 1) % 10 === 9) trace.push(h);
  }
  return trace;
}
