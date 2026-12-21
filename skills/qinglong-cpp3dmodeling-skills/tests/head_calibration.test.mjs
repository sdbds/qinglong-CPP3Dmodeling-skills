// Run with verification dependencies installed in scripts/ (npm install --prefix scripts --ignore-scripts).
import assert from 'node:assert/strict';
import test from 'node:test';

let findAnteriorChin;
let skipReason = false;
try {
  ({ findAnteriorChin } = await import('../scripts/verify_avatar.mjs'));
} catch (err) {
  if (err?.code === 'ERR_MODULE_NOT_FOUND') {
    skipReason = 'requires verification dependencies (run: npm install --prefix scripts --ignore-scripts)';
  } else {
    throw err;
  }
}

const ring = Array.from({length: 32}, (_, i) => ({
  x: 0.024 * Math.sin(i * Math.PI / 16), y: 1.373, z: 0.004 + 0.024 * Math.cos(i * Math.PI / 16)
}));
const head = [
  { x: -0.09, y: 1.52, z: 0 }, { x: 0.09, y: 1.52, z: 0 },
  { x: 0, y: 1.61, z: -0.09 }, { x: 0, y: 1.46, z: 0.105 },
  { x: 0, y: 1.379, z: 0.06 }, { x: 0, y: 1.375, z: 0.026 }
];

test('a broad rear neck ring cannot replace the lowest anterior chin', { skip: skipReason }, () => {
  for (const scale of [0.65, 1, 1.8]) {
    const pts = [...head,...ring].map(p => ({x:p.x*scale+1, y:p.y*scale, z:p.z*scale-3}));
    const chin = findAnteriorChin(pts);
    assert.ok(Math.abs(chin.y - 1.379 * scale) < 1e-7);
    assert.ok(Math.abs(chin.z - (0.06 * scale - 3)) < 1e-7);
  }
});

test('no speculative neck clipping on missing, flat or unconnected evidence', { skip: skipReason }, () => {
  assert.equal(findAnteriorChin([]), null);
  assert.equal(findAnteriorChin(head), null);
  assert.equal(findAnteriorChin(ring), null);
});

test('jaw and recessed neck have distinct depth and a bounded seam', { skip: skipReason }, () => {
  const chin = findAnteriorChin([...ring, ...head]);
  assert.equal(chin.neckFront, 0.028);
  assert.ok(chin.neckFront < chin.z);
  assert.deepEqual([chin.left, chin.right], [-0.024, 0.024]);
});
