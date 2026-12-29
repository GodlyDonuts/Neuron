// NumPy-compatible scoring, with no library dependencies or network requests.
"use strict";
function bytes(s) {
  return Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0));
}

function unpack(spec) {
  const weight = new Float32Array(bytes(spec.weight).buffer);
  const bias = new Float32Array(bytes(spec.bias).buffer);
  let pairs = null;
  if (spec.pairs) {
    // The packed quadratic coefficients are finite, little-endian binary16.
    const bits = new Uint16Array(bytes(spec.pairs).buffer);
    pairs = Float32Array.from(bits, (n) => {
      const exponent = (n >> 10) & 31;
      const mantissa = n & 1023;
      const size =
        exponent === 0
          ? mantissa * 2 ** -24
          : (1024 + mantissa) * 2 ** (exponent - 25);
      return n & 32768 ? -size : size;
    });
  }
  return { ...spec, weight, bias, pairs };
}

function at(image, x, y) {
  return x >= 0 && x < 28 && y >= 0 && y < 28 ? image[y * 28 + x] : 0;
}

function deskew(image, amount) {
  let mass = 0,
    cx = 0,
    cy = 0,
    cov = 0,
    variance = 0;
  for (let i = 0; i < 784; i++) {
    const x = i % 28,
      y = Math.floor(i / 28),
      p = image[i];
    mass += p;
    cx += p * x;
    cy += p * y;
    cov += p * x * y;
    variance += p * y * y;
  }
  mass = Math.max(mass, 1e-6);
  cx /= mass;
  cy /= mass;
  const shear =
    (amount * (cov / mass - cx * cy)) / Math.max(variance / mass - cy * cy, 1);
  const out = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    const dy = Math.floor(i / 28) - 13.5;
    const u = (i % 28) - 13.5 + cx + dy * shear,
      v = cy + dy;
    const x = Math.floor(u),
      y = Math.floor(v),
      fx = u - x,
      fy = v - y;
    out[i] =
      (1 - fy) * ((1 - fx) * at(image, x, y) + fx * at(image, x + 1, y)) +
      fy * ((1 - fx) * at(image, x, y + 1) + fx * at(image, x + 1, y + 1));
  }
  return out;
}

function histogram(image, spec) {
  const { cells, bins, extent, orient, power } = spec;
  const pixels = deskew(image, spec.deskew);
  const hist = new Float64Array(cells * cells * bins);
  const dir = Array.from({ length: bins }, (_, b) => [
    Math.cos((b * 2 * Math.PI) / bins),
    Math.sin((b * 2 * Math.PI) / bins),
  ]);
  for (let y = 0; y < 28; y++)
    for (let x = 0; x < 28; x++) {
      const dx = at(pixels, x + 1, y) - at(pixels, x - 1, y);
      const dy = at(pixels, x, y + 1) - at(pixels, x, y - 1);
      if (dx === 0 && dy === 0) continue;
      const magnitude = Math.sqrt(dx * dx + dy * dy + 1e-12);
      const u = ((x - 13.5) * cells) / extent + (cells - 1) / 2,
        v = ((y - 13.5) * cells) / extent + (cells - 1) / 2;
      for (let b = 0; b < bins; b++) {
        const dot = dx * dir[b][0] + dy * dir[b][1];
        if (dot <= 0) continue;
        const vote = dot * (dot / magnitude) ** (orient - 1);
        for (let j = Math.floor(v); j <= Math.floor(v) + 1; j++) {
          if (j < 0 || j >= cells) continue;
          for (let i = Math.floor(u); i <= Math.floor(u) + 1; i++) {
            if (i < 0 || i >= cells) continue;
            hist[(b * cells + j) * cells + i] +=
              vote * (1 - Math.abs(v - j)) * (1 - Math.abs(u - i));
          }
        }
      }
    }
  const h = hist.map((x) => x ** power);
  const length = Math.max(Math.hypot(...h), 1e-12);
  return h.map((x) => x / length);
}

function score(image, model) {
  const x = model.histogram ? histogram(image, model.histogram) : image;
  const s = Float64Array.from(model.bias);
  let k = 0;
  for (let i = 0; i < x.length; i++) {
    for (let c = 0; c < 10; c++) s[c] += x[i] * model.weight[10 * i + c];
    if (model.pairs) {
      for (let j = i; j < x.length; j++) {
        const product = x[i] * x[j];
        for (let c = 0; c < 10; c++) s[c] += product * model.pairs[k++];
      }
    }
  }
  return s;
}
