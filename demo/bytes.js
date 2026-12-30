"use strict";
function bytes(s) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(s);
  const binary = atob(s);
  const data = new Uint8Array(binary.length);
  for (let i = 0; i < data.length; i++) data[i] = binary.charCodeAt(i);
  return data;
}
