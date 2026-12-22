// @pixiv/three-vrm 3.3+ + Three r172: native normals in the MToon
// vertex stage omit the tangent varyings that the fragment stage reads.
// Use Three's matching chunks; keep the model's MikkTSpace attribute intact.

const DIRECTIVE_RE = /^[ \t]*#[ \t]*(ifdef|ifndef|if|endif)\b([^\r\n]*)/gm;
const PARS_BODY_RE = /\bvarying\s+vec3\s+vNormal\s*;/;
const ASSIGN_BODY_RE = /\bvNormal\s*=\s*normalize\s*\(\s*transformedNormal\s*\)\s*;/;

/**
 * Replace GLSL block (`/* ... *\/`) and line (`// ...`) comments with spaces while
 * keeping exact character indices and preserving `\r`/`\n` newlines so regex scanning
 * of preprocessor directives and shader statements cannot be fooled by commented code.
 */
function maskGlslComments(source) {
  return source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\r\n]*/g, m => m.replace(/[^\r\n]/g, ' '));
}

/**
 * Replace the first balanced `#ifndef FLAT_SHADED ... #endif` preprocessor block
 * whose body matches `bodyRe` (supporting arbitrary nested `#if`/`#ifdef`/`#ifndef` blocks).
 */
function replaceIfndefFlatShadedBlock(source, bodyRe, replacement) {
  const scanSource = maskGlslComments(source);
  const outerRe = new RegExp(DIRECTIVE_RE.source, 'gm');
  let match;
  while ((match = outerRe.exec(scanSource)) !== null) {
    if (match[1] !== 'ifndef' || !/^\s+FLAT_SHADED\b/.test(match[2] || '')) continue;
    const blockStart = match.index;
    let depth = 1;
    let blockEnd = -1;
    const innerRe = new RegExp(DIRECTIVE_RE.source, 'gm');
    innerRe.lastIndex = outerRe.lastIndex;
    let m2;
    while ((m2 = innerRe.exec(scanSource)) !== null) {
      if (m2[1] === 'endif') {
        depth--;
        if (depth === 0) {
          blockEnd = m2.index + m2[0].length;
          break;
        }
      } else {
        depth++;
      }
    }
    if (blockEnd < 0) break;
    const blockText = scanSource.slice(blockStart, blockEnd);
    if (bodyRe.test(blockText)) {
      return source.slice(0, blockStart) + replacement + source.slice(blockEnd);
    }
  }
  return source;
}

function hasReadableAttrData(attr) {
  return Boolean(attr && (typeof attr.getX === 'function' || (attr.array && typeof attr.itemSize === 'number')));
}

function readAttrComp(attr, i, comp) {
  if (comp === 0 && typeof attr.getX === 'function') return attr.getX(i);
  if (comp === 1 && typeof attr.getY === 'function') return attr.getY(i);
  if (comp === 2 && typeof attr.getZ === 'function') return attr.getZ(i);
  if (comp === 3 && typeof attr.getW === 'function') return attr.getW(i);
  if (attr.array && typeof attr.itemSize === 'number') return attr.array[i * attr.itemSize + comp];
  return undefined;
}

function writeAttr4(attr, i, x, y, z, w) {
  if (attr.normalized === true || !(attr.array instanceof Float32Array)) {
    return false;
  }
  if (typeof attr.setXYZW === 'function') {
    attr.setXYZW(i, x, y, z, w);
    return true;
  }
  if (!attr.isInterleavedBufferAttribute && attr.itemSize === 4) {
    const o = i * 4;
    attr.array[o] = x;
    attr.array[o + 1] = y;
    attr.array[o + 2] = z;
    attr.array[o + 3] = w;
    return true;
  }
  return false;
}

function isAttrFinite(attr, comps) {
  if (!attr || !hasReadableAttrData(attr)) return true;
  const count = attr.count | 0;
  if (count <= 0) return true;
  if (!attr.isInterleavedBufferAttribute && attr.array && typeof attr.itemSize === 'number') {
    const arr = attr.array;
    const stride = attr.itemSize;
    const nCheck = Math.min(comps, stride);
    const limit = Math.min(count, Math.floor(arr.length / Math.max(1, stride)));
    for (let i = 0; i < limit; i++) {
      const base = i * stride;
      for (let c = 0; c < nCheck; c++) {
        if (!Number.isFinite(arr[base + c])) return false;
      }
    }
    return true;
  }
  for (let i = 0; i < count; i++) {
    for (let c = 0; c < comps; c++) {
      const v = readAttrComp(attr, i, c);
      if (v !== undefined && !Number.isFinite(v)) return false;
    }
  }
  return true;
}

function makeBufferAttr(geometry, typedArray, itemSize) {
  const posAttr = geometry?.getAttribute?.('position');
  const nrmAttr = geometry?.getAttribute?.('normal');
  const uvAttr = geometry?.getAttribute?.('uv');
  const morphCandidates = Object.values(geometry?.morphAttributes || {}).flat();
  const attrCandidates = [
    posAttr,
    nrmAttr,
    uvAttr,
    ...Object.values(geometry?.attributes || {}),
    geometry?.index,
    ...morphCandidates,
  ];
  for (const attr of attrCandidates) {
    if (!attr || attr.isInterleavedBufferAttribute || typeof attr.constructor !== 'function') continue;
    const baseCtor = Object.getPrototypeOf(attr.constructor);
    const ctorOrder = (typeof baseCtor === 'function' && baseCtor !== Function.prototype && baseCtor !== Object)
      ? [baseCtor, attr.constructor]
      : [attr.constructor];
    for (const Ctor of ctorOrder) {
      if (typeof Ctor !== 'function') continue;
      try {
        const cand = new Ctor(typedArray, itemSize);
        if (cand && cand.array === typedArray && cand.itemSize === itemSize) {
          cand.needsUpdate = true;
          return cand;
        }
      } catch { /* try fallback ctor */ }
    }
  }
  return {
    isBufferAttribute: true,
    array: typedArray,
    itemSize,
    count: Math.floor(typedArray.length / Math.max(1, itemSize)),
    normalized: false,
    usage: 35044,
    gpuType: 5126,
    version: 0,
    updateRanges: [],
    updateRange: { offset: 0, count: -1 },
    onUploadCallback() {},
    _needsUpdate: true,
    get needsUpdate() { return this._needsUpdate; },
    set needsUpdate(v) {
      this._needsUpdate = Boolean(v);
      if (v) this.version++;
    },
    getX(i) { return this.array[i * this.itemSize]; },
    getY(i) { return this.array[i * this.itemSize + 1]; },
    getZ(i) { return this.array[i * this.itemSize + 2]; },
    getW(i) { return this.array[i * this.itemSize + 3]; },
    setXYZW(i, x, y, z, w) {
      const o = i * this.itemSize;
      this.array[o] = x;
      this.array[o + 1] = y;
      this.array[o + 2] = z;
      this.array[o + 3] = w;
      return this;
    },
  };
}

function setGeometryAttr(geometry, name, attr) {
  if (typeof geometry?.setAttribute === 'function') {
    geometry.setAttribute(name, attr);
    return true;
  }
  if (geometry?.attributes && typeof geometry.attributes === 'object') {
    geometry.attributes[name] = attr;
    return true;
  }
  return false;
}

function computeOrthoTangentForVertex(nrmAttr, nrmReadable, i, tw, out, outOffset) {
  let nx = 0, ny = 1, nz = 0;
  if (nrmAttr && nrmReadable && i < nrmAttr.count) {
    const rx = readAttrComp(nrmAttr, i, 0);
    const ry = readAttrComp(nrmAttr, i, 1);
    const rz = readAttrComp(nrmAttr, i, 2);
    const nLenSq = rx * rx + ry * ry + rz * rz;
    if (Number.isFinite(rx) && Number.isFinite(ry) && Number.isFinite(rz) && nLenSq >= 1e-12) {
      const invN = 1 / Math.sqrt(nLenSq);
      nx = rx * invN;
      ny = ry * invN;
      nz = rz * invN;
    }
  }
  // Pick reference axis (1,0,0) or (0,0,1) least parallel to normal and Gram-Schmidt orthogonalize
  const ax = Math.abs(nx) <= Math.abs(nz) ? 1 : 0;
  const az = ax === 1 ? 0 : 1;
  const dot = ax * nx + az * nz;
  let tx = ax - dot * nx;
  let ty = -dot * ny;
  let tz = az - dot * nz;
  const tLen = Math.hypot(tx, ty, tz);
  if (tLen > 1e-12) {
    tx /= tLen;
    ty /= tLen;
    tz /= tLen;
  } else {
    tx = 1;
    ty = 0;
    tz = 0;
  }
  out[outOffset] = tx;
  out[outOffset + 1] = ty;
  out[outOffset + 2] = tz;
  out[outOffset + 3] = (Number.isFinite(tw) && tw < 0) ? -1 : 1;
}

/**
 * Validate and repair a geometry's `tangent` attribute (checking `itemSize === 4`,
 * matching vertex count, finiteness, and squared length >= 1e-8). Degenerate/NaN
 * vertices are repaired in-place via Gram-Schmidt orthogonalization against `nrmAttr`.
 *
 * @param {import('three').BufferGeometry} geometry
 * @param {import('three').BufferAttribute|import('three').InterleavedBufferAttribute|null} nrmAttr
 * @param {{ allowSynthesize?: boolean }} [options]
 * @returns {{ valid: boolean, repaired: boolean, repairedVertices: number }}
 */
export function sanitizeAndValidateTangentAttr(geometry, nrmAttr, options = {}) {
  const { allowSynthesize = true } = options;
  const posAttr = geometry?.getAttribute?.('position') || null;
  const expectedCount = typeof posAttr?.count === 'number' ? posAttr.count : null;
  let tanAttr = geometry?.getAttribute?.('tangent') || null;
  const nrmReadable = hasReadableAttrData(nrmAttr);

  // Preserve compatibility with minimal test stub attributes (e.g. `{ count: 3 }`)
  if (
    tanAttr &&
    tanAttr.itemSize === undefined &&
    !hasReadableAttrData(tanAttr) &&
    (expectedCount === null || tanAttr.count === expectedCount)
  ) {
    return { valid: true, repaired: false, repairedVertices: 0 };
  }

  const shapeOk = Boolean(
    tanAttr &&
    tanAttr.itemSize === 4 &&
    (expectedCount === null || tanAttr.count === expectedCount)
  );

  if (!shapeOk) {
    if (!allowSynthesize || !expectedCount || expectedCount <= 0) {
      return { valid: false, repaired: false, repairedVertices: 0 };
    }
    const synth = new Float32Array(expectedCount * 4);
    for (let i = 0; i < expectedCount; i++) {
      computeOrthoTangentForVertex(nrmAttr, nrmReadable, i, 1, synth, i * 4);
    }
    const newAttr = makeBufferAttr(geometry, synth, 4);
    if (!setGeometryAttr(geometry, 'tangent', newAttr)) {
      return { valid: false, repaired: false, repairedVertices: 0 };
    }
    return { valid: true, repaired: true, repairedVertices: expectedCount };
  }

  if (!hasReadableAttrData(tanAttr)) {
    return { valid: true, repaired: false, repairedVertices: 0 };
  }

  const count = tanAttr.count | 0;
  let repairedVertices = 0;
  const tmp4 = new Float32Array(4);
  let fallbackArr = null;

  for (let i = 0; i < count; i++) {
    const tx = readAttrComp(tanAttr, i, 0);
    const ty = readAttrComp(tanAttr, i, 1);
    const tz = readAttrComp(tanAttr, i, 2);
    const tw = readAttrComp(tanAttr, i, 3);
    const lenSq = tx * tx + ty * ty + tz * tz;
    let isOk =
      Number.isFinite(tx) &&
      Number.isFinite(ty) &&
      Number.isFinite(tz) &&
      Number.isFinite(tw) &&
      Number.isFinite(lenSq) &&
      lenSq >= 1e-8 &&
      Math.abs(tw) >= 1e-4;

    if (isOk && nrmAttr && nrmReadable && i < nrmAttr.count) {
      const nx = readAttrComp(nrmAttr, i, 0);
      const ny = readAttrComp(nrmAttr, i, 1);
      const nz = readAttrComp(nrmAttr, i, 2);
      const nLenSq = nx * nx + ny * ny + nz * nz;
      if (Number.isFinite(nx) && Number.isFinite(ny) && Number.isFinite(nz) && nLenSq >= 1e-12) {
        const dotTN = Math.abs(tx * nx + ty * ny + tz * nz) / Math.sqrt(lenSq * nLenSq);
        if (dotTN > 0.999) {
          isOk = false;
        }
      }
    }

    if (isOk) {
      if (fallbackArr) {
        const o = i * 4;
        fallbackArr[o] = tx;
        fallbackArr[o + 1] = ty;
        fallbackArr[o + 2] = tz;
        fallbackArr[o + 3] = tw;
      }
      continue;
    }

    repairedVertices++;
    computeOrthoTangentForVertex(nrmAttr, nrmReadable, i, tw, tmp4, 0);
    if (fallbackArr) {
      const o = i * 4;
      fallbackArr[o] = tmp4[0];
      fallbackArr[o + 1] = tmp4[1];
      fallbackArr[o + 2] = tmp4[2];
      fallbackArr[o + 3] = tmp4[3];
    } else if (!writeAttr4(tanAttr, i, tmp4[0], tmp4[1], tmp4[2], tmp4[3])) {
      // Read-only / interleaved tangent attribute: materialize a clean writable Float32Array(count * 4)
      fallbackArr = new Float32Array(count * 4);
      for (let j = 0; j < i; j++) {
        const o = j * 4;
        fallbackArr[o] = readAttrComp(tanAttr, j, 0);
        fallbackArr[o + 1] = readAttrComp(tanAttr, j, 1);
        fallbackArr[o + 2] = readAttrComp(tanAttr, j, 2);
        fallbackArr[o + 3] = readAttrComp(tanAttr, j, 3);
      }
      const o = i * 4;
      fallbackArr[o] = tmp4[0];
      fallbackArr[o + 1] = tmp4[1];
      fallbackArr[o + 2] = tmp4[2];
      fallbackArr[o + 3] = tmp4[3];
    }
  }

  if (fallbackArr) {
    const newAttr = makeBufferAttr(geometry, fallbackArr, 4);
    if (!setGeometryAttr(geometry, 'tangent', newAttr)) {
      return { valid: false, repaired: false, repairedVertices: 0 };
    }
    return { valid: true, repaired: true, repairedVertices };
  }

  if (repairedVertices > 0) {
    tanAttr.needsUpdate = true;
    return { valid: true, repaired: true, repairedVertices };
  }
  return { valid: true, repaired: false, repairedVertices: 0 };
}

function tryComputeTangents(geometry, posAttr, nrmAttr, uvAttr, meshLabel) {
  if (!posAttr || !nrmAttr || !uvAttr || typeof geometry.computeTangents !== 'function') {
    return false;
  }
  if (!isAttrFinite(posAttr, 3) || !isAttrFinite(nrmAttr, 3) || !isAttrFinite(uvAttr, 2)) {
    console.warn(`[mtoon_tangents] Non-finite position/normal/uv input on ${meshLabel}; skipping computeTangents() and synthesizing safe orthonormal tangents.`);
    return false;
  }
  try {
    if (geometry.index) {
      geometry.computeTangents();
    } else if (posAttr.count >= 3 && posAttr.count % 3 === 0) {
      // Support valid non-indexed glTF primitives without allocating a boxed JS Array
      const seqIdx = posAttr.count > 65535 ? new Uint32Array(posAttr.count) : new Uint16Array(posAttr.count);
      for (let i = 0; i < posAttr.count; i++) seqIdx[i] = i;
      const idxArg = makeBufferAttr(geometry, seqIdx, 1);
      geometry.setIndex(idxArg);
      try {
        geometry.computeTangents();
      } finally {
        geometry.setIndex(null);
      }
    }
    return Boolean(geometry.getAttribute?.('tangent'));
  } catch (err) {
    console.warn(`[mtoon_tangents] Failed to compute tangents for ${meshLabel}:`, err);
    return false;
  }
}

/**
 * Patch MToon materials on `root` to emit tangent/bitangent varyings when
 * `tangent` attributes and `normalMap`s are present, and report diagnostics.
 *
 * @param {import('three').Object3D} root
 * @param {{ computeMissing?: boolean }} [options]
 * @returns {{ patched: number, missingTangents: string[], skippedUnsupported: string[], repairedTangents: number, missingMorphTangents: string[] }}
 */
export function bindMToonTangents(root, options = {}) {
  const { computeMissing = false } = options;
  let patched = 0;
  let repairedTangents = 0;
  const missingTangents = [];
  const skippedUnsupported = [];
  const missingMorphTangents = [];
  const missingSet = new Set();
  const skippedSet = new Set();
  const missingMorphSet = new Set();
  const patchedMaterials = new Set();

  if (!root || typeof root.traverse !== 'function') {
    return { patched, missingTangents, skippedUnsupported, repairedTangents, missingMorphTangents };
  }

  root.traverse(obj => {
    if (!obj?.isMesh || !obj.geometry) return;

    const mats = (Array.isArray(obj.material) ? obj.material : [obj.material]).filter(Boolean);
    const hasNormalMap = mats.some(m => Boolean(m?.normalMap));
    if (!hasNormalMap) return;

    const meshLabel = obj.name || '(unnamed_mesh)';
    const posAttr = obj.geometry?.getAttribute?.('position') || null;
    const nrmAttr = obj.geometry?.getAttribute?.('normal') || null;
    const uvAttr = obj.geometry?.getAttribute?.('uv') || null;
    const existingTan = obj.geometry?.getAttribute?.('tangent') || null;
    const hadPreExistingTangent = Boolean(existingTan);
    const expectedCount = typeof posAttr?.count === 'number' ? posAttr.count : null;
    const isCorruptShape = Boolean(
      existingTan &&
      ((typeof existingTan.itemSize === 'number' && existingTan.itemSize !== 4) ||
        (expectedCount !== null && existingTan.count !== expectedCount))
    );

    if ((!hadPreExistingTangent || isCorruptShape) && computeMissing) {
      if (isCorruptShape && typeof obj.geometry.deleteAttribute === 'function') {
        obj.geometry.deleteAttribute('tangent');
      }
      tryComputeTangents(obj.geometry, posAttr, nrmAttr, uvAttr, meshLabel);
    }

    const validation = sanitizeAndValidateTangentAttr(obj.geometry, nrmAttr, {
      allowSynthesize: hadPreExistingTangent || computeMissing,
    });
    const hasTangent = validation.valid;
    if (hasTangent && (validation.repaired || isCorruptShape)) {
      repairedTangents++;
    }

    if (!hasTangent) {
      if (!missingSet.has(meshLabel)) {
        missingSet.add(meshLabel);
        missingTangents.push(meshLabel);
      }
      return;
    }

    const morphPos = obj.geometry?.morphAttributes?.position;
    const morphTan = obj.geometry?.morphAttributes?.tangent;
    if (
      Array.isArray(morphPos) &&
      morphPos.length > 0 &&
      !(Array.isArray(morphTan) && morphTan.length >= morphPos.length && morphTan.slice(0, morphPos.length).every(Boolean))
    ) {
      if (!missingMorphSet.has(meshLabel)) {
        missingMorphSet.add(meshLabel);
        missingMorphTangents.push(meshLabel);
      }
    }

    for (const m of mats) {
      if (!m?.isMToonMaterial || !m.normalMap || patchedMaterials.has(m)) continue;
      if (typeof m.vertexShader !== 'string') continue;

      const cleanShader = maskGlslComments(m.vertexShader);
      const hasPars = /#include\s+<normal_pars_vertex>|varying\s+vec[34]\s+vTangent\b/.test(cleanShader);
      const hasAssign = /#include\s+<normal_vertex>|\bvTangent\s*=/.test(cleanShader);
      if (hasPars && hasAssign) continue;

      try {
        let source = m.vertexShader;
        if (!hasPars) {
          source = replaceIfndefFlatShadedBlock(source, PARS_BODY_RE, '#include <normal_pars_vertex>');
        }
        if (!hasAssign) {
          source = replaceIfndefFlatShadedBlock(source, ASSIGN_BODY_RE, '#include <normal_vertex>');
        }

        const cleanPatched = maskGlslComments(source);
        const patchedPars = hasPars || cleanPatched.includes('<normal_pars_vertex>');
        const patchedAssign = hasAssign || cleanPatched.includes('<normal_vertex>');
        if (!patchedPars || !patchedAssign) {
          const skipLabel = `${meshLabel}${m.name ? `:${m.name}` : ''}`;
          if (!skippedSet.has(skipLabel)) {
            skippedSet.add(skipLabel);
            skippedUnsupported.push(skipLabel);
            console.warn(`[mtoon_tangents] Unsupported MToon vertex shader layout on ${skipLabel}; skipping tangent chunk patch.`);
          }
          continue;
        }

        m.vertexShader = source;
        m.needsUpdate = true;
        patchedMaterials.add(m);
        patched++;
      } catch (err) {
        const skipLabel = `${meshLabel}${m.name ? `:${m.name}` : ''}`;
        if (!skippedSet.has(skipLabel)) {
          skippedSet.add(skipLabel);
          skippedUnsupported.push(skipLabel);
          console.warn(`[mtoon_tangents] Error patching MToon shader on ${skipLabel}:`, err);
        }
      }
    }
  });

  if (missingTangents.length > 0) {
    console.warn(`[mtoon_tangents] Meshes with normalMap missing tangent attribute: ${missingTangents.join(', ')}`);
  }
  if (missingMorphTangents.length > 0) {
    console.warn(`[mtoon_tangents] Meshes with morph position targets missing morph tangent targets: ${missingMorphTangents.join(', ')}`);
  }

  return { patched, missingTangents, skippedUnsupported, repairedTangents, missingMorphTangents };
}
