#!/usr/bin/env node
/**
 * Headless Multi-Stage Visual & Deformation Verifier (Three.js + @pixiv/three-vrm + Playwright)
 *
 * Modes (comma-separated or "all" in a single browser/model session):
 *   clay          Stage 3: Neutral grey clay + clean quad-edge wireframe turnaround + high-angle oblique face sheet (stage3_oblique_face.png)
 *   ortho         Stage 3-7: Clean camera-lit 8-view orthographic renders (head_*, body_*) + semantic face/hair masks (masks/head_*)
 *                            for check_silhouette.py, check_face_likeness.py, and check_body_likeness.py
 *                 With clay on GLB: matching camera-space head normals in normals/head_*.png for advisory Stage 3 comparison.
 *   hair_segments Stage 3B/4: 4-segment hair isolation sheet (stage3_hair_segments.png: Front/Side/Back/Top/All x 4 views)
 *                            + individual 1024px ortho renders (hair_segments/{front,side,back,top}/head_*.png)
 *   strip         Stage 3/5: Hide garments/gloves/shoes/socks to inspect bare body, 5 fingers, and feet
 *   stage4      Stage 4: Orthographic turnaround + Perspective FoV 38 turnaround (incl. high/low/closeups)
 *                        + High-Angle Oblique Face Sheet (stage4_oblique_face.png)
 *                        + Dynamic 3-Light Rotation Sheet (front-key, side-key, back-rim)
 *                        + Zoomed 6-Tile Garment Detail Close-Up Plate (stage4_garment_closeups.png)
 *   rig         Stage 5: Live skinned deformation stress sheet (A-pose, overhead+elbow, seated 90 deg,
 *                        twist, head turn, finger fist, hip-sway SpringBone tests, posed bare-body strip)
 *   expressions Stage 6: 26-key / 36-expression (46-tile) contact sheet (front, +/-45 deg; 0.25/0.5/0.75/1.0 blink & 0.5/1.0 weight;
 *                        lookUp/Down/Left/Right gaze; happy+blink, happy+lookLeft & surprised+aa override checks; pixel-delta audit)
 *   motion      Stage 7: VRMA playback (@pixiv/three-vrm-animation) or built-in procedural walk loop
 *   all         Run all applicable modes (skips VRM-only rig/expressions/motion with warning on non-VRM GLB)
 *
 * Usage:
 *   npm install --prefix <scripts_dir> --ignore-scripts
 *   node verify_avatar.mjs <model.vrm|glb> [options]
 *
 * Options:
 *   --mode <modes>          Comma-separated modes or "all" (default: stage4)
 *   --out <dir>             Output directory for rendered PNGs and reports (default: build/qa)
 *   --vrma <clip.vrma>      VRMA animation clip to play in motion mode (fails if 0 clips/tracks)
 *   --channel <name>        Browser channel: auto | msedge | chrome | chromium | bundled (default: auto)
 *   --software              Force headless ANGLE / SwiftShader for hosts without a GPU
 *   --skip-validate         Skip gltf-validator preflight check
 *   --fail-fast             Skip Chromium launch/rendering when gltf-validator fails with errors
 *   --eval-timeout-ms <ms>  Timeout in milliseconds for browser rendering evaluation (default: 180000)
 *   --head-only-portrait    Hide body/garments during head_* ortho & masks when views/head_*.png omit shoulders
 *   --head-frame-mode <m>   Head portrait framing in ortho mode: tight | full | auto (default: auto)
 *   --hair-segments <list>  Toggle visible hair segments globally (clay/ortho/stage4/strip/rig/expressions/motion): all | none | comma-list of front,side,back,top,base,nobase
 *   --report <path>         Path for structured JSON QA report (default: <out>/verify_report.json)
 *   -h, --help              Show this help message
 */

import { chromium } from 'playwright-core';
import { createHash } from 'node:crypto';
import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import validator from 'gltf-validator';
import { diagnostic, displayPath } from './report_paths.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export const CONCRETE_MODES = ['clay', 'ortho', 'strip', 'stage4', 'rig', 'expressions', 'motion'];
export const EXTRA_MODES = ['hair_segments'];
export const VALID_MODES = [...CONCRETE_MODES, ...EXTRA_MODES, 'all'];
export const VALID_HAIR_SEGMENT_TOKENS = ['all', 'none', 'front', 'side', 'back', 'top', 'base', 'nobase'];
export const VALID_CHANNELS = ['auto', 'msedge', 'chrome', 'chromium', 'bundled'];
export const VALID_HEAD_FRAME_MODES = ['tight', 'full', 'auto'];
const VRM_ONLY_MODES = new Set(['rig', 'expressions', 'motion']);

export function resolveHairSegmentList(spec) {
  if (spec === undefined || spec === null) {
    return null; // Unfiltered default ('all': all segments + Hair_Base visible)
  }
  const raw = String(spec).trim().toLowerCase();
  if (!raw) {
    throw new Error(`Invalid --hair-segments "${spec}". Allowed: ${VALID_HAIR_SEGMENT_TOKENS.join(', ')}`);
  }
  const toks = raw.split(',').map(s => s.trim());
  if (toks.length === 0 || toks.some(t => !t)) {
    throw new Error(`Invalid --hair-segments "${spec}". Allowed: ${VALID_HAIR_SEGMENT_TOKENS.join(', ')}`);
  }
  for (const t of toks) {
    if (!VALID_HAIR_SEGMENT_TOKENS.includes(t)) {
      throw new Error(`Unknown --hair-segments token "${t}". Allowed: ${VALID_HAIR_SEGMENT_TOKENS.join(', ')}`);
    }
  }
  const tokSet = new Set(toks);
  const hasAll = tokSet.has('all');
  const hasNone = tokSet.has('none');
  const hasBase = tokSet.has('base');
  const hasNoBase = tokSet.has('nobase');
  const explicitSegs = ['front', 'side', 'back', 'top', 'base'].filter(s => tokSet.has(s));

  if (hasAll && hasNone) {
    throw new Error(`Conflicting --hair-segments "${spec}": cannot combine "all" with "none".`);
  }
  if (hasNone && tokSet.size > 1) {
    throw new Error(`Conflicting --hair-segments "${spec}": "none" cannot be combined with other tokens.`);
  }
  if (hasAll && explicitSegs.length > 0) {
    throw new Error(`Conflicting --hair-segments "${spec}": "all" cannot be combined with explicit segments (${explicitSegs.join(', ')}).`);
  }
  if (hasBase && hasNoBase) {
    throw new Error(`Conflicting --hair-segments "${spec}": cannot combine "base" with "nobase".`);
  }

  if (hasAll) {
    if (hasNoBase) return ['front', 'side', 'back', 'top'];
    return null; // Unfiltered (all segments + Hair_Base visible)
  }
  if (hasNone) {
    return []; // Hide all 4 hair segments AND Hair_Base (bare head)
  }
  const active = new Set();
  for (const t of toks) {
    if (t === 'front' || t === 'side' || t === 'back' || t === 'top' || t === 'base') {
      active.add(t);
    }
  }
  if (hasNoBase && active.size === 0) {
    return ['front', 'side', 'back', 'top'];
  }
  // Keep Hair_Base scalp cap visible by default when inspecting hair segments unless `nobase` was passed
  if (!hasNoBase && active.size > 0) {
    active.add('base');
  }
  return Array.from(active);
}

export const ANIMAL_EAR_RE = /(?:^|[^a-z])(?:animal|kemono|kemonomimi|bunny|rabbit|cat|neko|fox|kitsune|wolf|dog|inu|bear|mouse|sheep|goat|deer|elf|demon|lop|floppy|droop)_?ears?(?:[^a-z]|$)/i;

export function isAutoAnimalEarBox(ear, face, pureFaceW, pureFaceH) {
  if (!ear || !face) return false;
  const fw = Math.max(1e-4, pureFaceW);
  const fh = Math.max(1e-4, pureFaceH);
  const latExtLeft = face.minX - ear.minX;
  const latExtRight = ear.maxX - face.maxX;
  const topExt = ear.maxY - face.maxY;
  const earW = ear.maxX - ear.minX;
  const earH = ear.maxY - ear.minY;
  const isBilateralSpan = (ear.minX < face.minX + 0.25 * fw) && (ear.maxX > face.maxX - 0.25 * fw);
  return (
    latExtLeft > 0.35 * fw ||
    latExtRight > 0.35 * fw ||
    topExt > 0.08 * fh ||
    earH > 0.45 * fh ||
    (!isBilateralSpan && earW > 0.45 * fh)
  );
}

// A Face mesh may terminate at a wide, planar neck seam below the actual chin.
// Work in world space (+Z forward) and leave uncertain or nonstandard meshes alone.
export function findAnteriorChin(points) {
  if (!points.length) return null;
  let minX = Infinity, maxX = -Infinity, floor = Infinity, top = -Infinity, front = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    floor = Math.min(floor, p.y);
    top = Math.max(top, p.y);
    front = Math.max(front, p.z);
  }
  const h = top - floor, w = maxX - minX;
  if (!(h > 0 && w > 0)) return null;
  const ring = points.filter(p => p.y - floor <= h * 0.002);
  if (ring.length < 8) return null;
  let left = Infinity, right = -Infinity, neckFront = -Infinity;
  for (const p of ring) {
    left = Math.min(left, p.x);
    right = Math.max(right, p.x);
    neckFront = Math.max(neckFront, p.z);
  }
  const mid = (minX + maxX) / 2;
  if (left >= mid || right <= mid || right - left < w * 0.12 || front - neckFront < w * 0.1) return null;
  const anterior = neckFront + (front - neckFront) * 0.2;
  let chin = null;
  for (const p of points) {
    if (Math.abs(p.x - mid) > w * 0.1 || p.z < anterior) continue;
    if (!chin || p.y < chin.y) chin = p;
  }
  if (!chin || chin.y - floor >= h * 0.4) return null;
  return { x: mid, y: chin.y, z: chin.z, left, right, neckFront };
}

export function computeAdaptiveHeadFrame({
  headBoxEmpty,
  headMinY,
  headMaxY,
  headW,
  headD,
  headTop,
  headSpan,
  headOnlyPortrait,
  headFrameMode = 'auto',
}) {
  const fullHeadSpanY = headBoxEmpty ? 0 : (headMaxY - headMinY);
  const useFullFrame =
    !headBoxEmpty &&
    (headFrameMode === 'full' || (headFrameMode === 'auto' && headOnlyPortrait)) &&
    fullHeadSpanY > headSpan * 1.35;

  if (useFullFrame) {
    const effectiveMinY = Math.max(headMinY, headTop - headSpan * 2.45);
    const effectiveH = Math.max(headSpan * 1.48, (headTop - effectiveMinY) * 1.08);
    return {
      frontHeadSpan: Math.max(effectiveH, headW * 1.08),
      sideHeadSpan: Math.max(effectiveH, headD * 1.08),
      headFrameTargetY: headTop - effectiveH * 0.48,
      usedFullHeadFrame: true,
    };
  }
  return {
    frontHeadSpan: Math.max(headSpan * 1.48, headW * 1.08),
    sideHeadSpan: Math.max(headSpan * 1.48, headD * 1.08),
    headFrameTargetY: headTop - headSpan * 1.48 * 0.47,
    usedFullHeadFrame: false,
  };
}

const USAGE =
  'Usage: node verify_avatar.mjs <model.vrm|glb> [--mode <clay|ortho|hair_segments|strip|stage4|rig|expressions|motion|all>] ' +
  '[--out <dir>] [--vrma clip.vrma] [--channel auto|msedge|chrome|chromium|bundled] ' +
  '[--software] [--skip-validate] [--fail-fast] [--eval-timeout-ms <ms>] [--head-only-portrait] [--head-frame-mode tight|full|auto] ' +
  '[--hair-segments all|none|front,side,back,top[,base|nobase]] [--report <path>]';

export function parseArgs(argv) {
  const args = {
    model: null,
    mode: 'stage4',
    modes: ['stage4'],
    usedAll: false,
    explicitVrmModes: [],
    out: 'build/qa',
    vrma: null,
    skipValidate: false,
    failFast: false,
    evalTimeoutMs: 180000,
    headOnlyPortrait: false,
    headFrameMode: 'auto',
    hairSegments: 'all',
    hairSegmentList: null,
    channel: 'auto',
    software: process.env.AVATAR_SOFTWARE_RENDERING === '1',
    report: null,
    help: false,
  };
  const pos = [];
  const takeValue = (flag, idx) => {
    if (idx + 1 >= argv.length) {
      throw new Error(`${flag} requires a value`);
    }
    const val = argv[idx + 1];
    if (!val || (val.startsWith('-') && !/^-\d/.test(val))) {
      throw new Error(`${flag} requires a non-flag value (got "${val}")`);
    }
    return val;
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') {
      args.help = true;
      return args;
    } else if (a === '--mode') {
      args.mode = takeValue(a, i++);
    } else if (a === '--out') {
      args.out = takeValue(a, i++);
    } else if (a === '--vrma') {
      args.vrma = takeValue(a, i++);
    } else if (a === '--channel') {
      args.channel = takeValue(a, i++);
      if (!VALID_CHANNELS.includes(args.channel)) {
        throw new Error(`Invalid --channel "${args.channel}". Allowed: ${VALID_CHANNELS.join(', ')}`);
      }
    } else if (a === '--report') {
      args.report = takeValue(a, i++);
    } else if (a === '--software') {
      args.software = true;
    } else if (a === '--skip-validate') {
      args.skipValidate = true;
    } else if (a === '--fail-fast') {
      args.failFast = true;
    } else if (a === '--eval-timeout-ms') {
      const rawMs = takeValue(a, i++);
      const ms = Number(rawMs);
      if (!Number.isInteger(ms) || ms <= 0) {
        throw new Error(`Invalid --eval-timeout-ms "${rawMs}". Expected a positive integer.`);
      }
      args.evalTimeoutMs = ms;
    } else if (a === '--head-only-portrait') {
      args.headOnlyPortrait = true;
    } else if (a === '--head-frame-mode') {
      args.headFrameMode = takeValue(a, i++);
      if (!VALID_HEAD_FRAME_MODES.includes(args.headFrameMode)) {
        throw new Error(`Invalid --head-frame-mode "${args.headFrameMode}". Allowed: ${VALID_HEAD_FRAME_MODES.join(', ')}`);
      }
    } else if (a === '--hair-segments') {
      args.hairSegments = takeValue(a, i++);
      args.hairSegmentList = resolveHairSegmentList(args.hairSegments);
    } else if (a.startsWith('-')) {
      throw new Error(`Unknown option: ${a}`);
    } else {
      pos.push(a);
    }
  }

  if (pos.length > 1) {
    throw new Error(`Unexpected extra positional arguments: ${pos.slice(1).join(' ')}`);
  }
  args.model = pos[0] || null;
  if (!args.model) {
    throw new Error('Missing required <model.vrm|glb> positional argument');
  }

  const parts = args.mode.split(',').map(s => s.trim());
  if (parts.length === 0 || parts.some(p => !p)) {
    throw new Error(`Invalid --mode "${args.mode}". Allowed: ${VALID_MODES.join(', ')}`);
  }
  for (const p of parts) {
    if (!VALID_MODES.includes(p)) {
      throw new Error(`Unknown --mode "${p}". Allowed: ${VALID_MODES.join(', ')}`);
    }
  }

  const expanded = [];
  const seen = new Set();
  for (const p of parts) {
    if (p === 'all') {
      args.usedAll = true;
      for (const cm of CONCRETE_MODES) {
        if (!seen.has(cm)) {
          seen.add(cm);
          expanded.push(cm);
        }
      }
    } else {
      if (VRM_ONLY_MODES.has(p) && !args.explicitVrmModes.includes(p)) {
        args.explicitVrmModes.push(p);
      }
      if (!seen.has(p)) {
        seen.add(p);
        expanded.push(p);
      }
    }
  }
  args.modes = expanded;
  return args;
}

async function launchBrowser(channel, software) {
  const baseArgs = ['--enable-unsafe-swiftshader', '--disable-background-networking'];
  if (software) baseArgs.push('--use-gl=angle', '--use-angle=swiftshader');
  if (channel === 'chromium' || channel === 'bundled') {
    return chromium.launch({ headless: true, args: baseArgs });
  }
  if (channel && channel !== 'auto') {
    return chromium.launch({ channel, headless: true, args: baseArgs });
  }
  const attempts = process.platform === 'win32'
    ? [
        { label: 'msedge', opts: { channel: 'msedge', headless: true, args: baseArgs } },
        { label: 'chrome', opts: { channel: 'chrome', headless: true, args: baseArgs } },
        { label: 'chromium', opts: { headless: true, args: baseArgs } },
      ]
    : [
        { label: 'chromium', opts: { headless: true, args: baseArgs } },
        { label: 'chrome', opts: { channel: 'chrome', headless: true, args: baseArgs } },
        { label: 'msedge', opts: { channel: 'msedge', headless: true, args: baseArgs } },
      ];
  const failures = [];
  for (const attempt of attempts) {
    try {
      return await chromium.launch(attempt.opts);
    } catch (err) {
      failures.push(`${attempt.label}: ${diagnostic(err)}`);
    }
  }
  throw new Error(`Failed to launch Chromium via --channel auto (${failures.join(' | ')})`);
}

const MIME_TYPES = {
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.png': 'image/png',
};

async function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(`Error: ${diagnostic(err)}\n${USAGE}`);
    process.exit(2);
  }
  if (opts.help) {
    console.log(USAGE);
    process.exit(0);
  }

  const reportPath = opts.report ? path.resolve(opts.report) : path.resolve(path.join(opts.out, 'verify_report.json'));
  await fs.mkdir(opts.out, { recursive: true });
  await fs.mkdir(path.dirname(reportPath), { recursive: true });

  const qaReport = {
    ok: false,
    modes: [],
    hasVrm: false,
    vrmVersion: null,
    hairSegmentsFilter: opts.hairSegmentList,
    hairSegmentsDetected: { base: [], front: [], side: [], back: [], top: [] },
    bounds: null,
    tangentAudit: { patched: 0, missingTangents: [], skippedUnsupported: [], repairedTangents: 0, missingMorphTangents: [] },
    gltfValidator: { skipped: Boolean(opts.skipValidate), numErrors: 0, numWarnings: 0, numInfos: 0, numHints: 0 },
    missingBones: [],
    missingExpressions: [],
    expressionDeltas: {},
    overrideChecks: {},
    warnings: [],
    errors: [],
    files: [],
  };

  let browser = null;
  try {
    const modelBytes = await fs.readFile(opts.model);
    const vrmaBytes = opts.vrma ? await fs.readFile(opts.vrma) : null;

    if (!opts.skipValidate) {
      const report = await validator.validateBytes(modelBytes, { maxIssues: 0 });
      const valPath = path.join(opts.out, 'gltf_validator.json');
      await fs.writeFile(valPath, JSON.stringify(report.issues, null, 2));
      qaReport.gltfValidator = {
        skipped: false,
        numErrors: report.issues.numErrors || 0,
        numWarnings: report.issues.numWarnings || 0,
        numInfos: report.issues.numInfos || 0,
        numHints: report.issues.numHints || 0,
        reportPath: displayPath(valPath),
      };
      console.log(
        `gltf-validator: errors=${qaReport.gltfValidator.numErrors}, warnings=${qaReport.gltfValidator.numWarnings}, infos=${qaReport.gltfValidator.numInfos}`
      );
      if (qaReport.gltfValidator.numErrors > 0) {
        const msg = `gltf-validator FAILED with ${qaReport.gltfValidator.numErrors} error(s). See ${displayPath(valPath)}`;
        console.error(msg);
        qaReport.errors.push(msg);
        if (opts.failFast) {
          console.error('Skipping Chromium rendering due to --fail-fast after gltf-validator failure.');
          return;
        }
      }
    }

    browser = await launchBrowser(opts.channel, opts.software);
    const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
    const renderingErrors = [];
    page.on('console', m => {
      if (m.type() === 'error') {
        renderingErrors.push(diagnostic(m.text()));
        console.error('[browser]', diagnostic(m.text()));
      }
    });
    page.on('pageerror', e => {
      renderingErrors.push(diagnostic(e));
      console.error('[pageerror]', diagnostic(e));
    });

    const rootOrigin = 'http://avatar.local';
    const nodeModules = path.resolve(__dirname, 'node_modules');

    await page.route('**/*', async req => {
      const url = req.request().url();
      let parsed;
      try {
        parsed = new URL(url);
      } catch {
        return req.abort();
      }
      if (parsed.origin !== rootOrigin) {
        return req.abort();
      }
      const pathname = parsed.pathname;
      if (pathname === '/') {
        return req.fulfill({
          contentType: 'text/html; charset=utf-8',
          body: `<!doctype html><html><head><script type="importmap">{"imports":{
            "three":"/nm/three/build/three.module.js",
            "three/addons/":"/nm/three/examples/jsm/",
            "@pixiv/three-vrm":"/nm/@pixiv/three-vrm/lib/three-vrm.module.js",
            "@pixiv/three-vrm-animation":"/nm/@pixiv/three-vrm-animation/lib/three-vrm-animation.module.js"
          }}</script></head><body style="margin:0;overflow:hidden"></body></html>`,
        });
      }
      if (pathname === '/model.vrm') {
        return req.fulfill({ contentType: 'model/gltf-binary', body: modelBytes });
      }
      if (pathname === '/mtoon_tangents.mjs') {
        return req.fulfill({
          contentType: 'text/javascript; charset=utf-8',
          body: await fs.readFile(path.join(__dirname, 'mtoon_tangents.mjs')),
        });
      }
      if (pathname === '/clip.vrma' && vrmaBytes) {
        return req.fulfill({ contentType: 'model/gltf-binary', body: vrmaBytes });
      }
      if (pathname.startsWith('/nm/')) {
        let rel;
        try {
          rel = decodeURIComponent(pathname.slice('/nm/'.length));
        } catch {
          return req.abort();
        }
        const local = path.resolve(nodeModules, rel);
        if (local !== nodeModules && !local.startsWith(nodeModules + path.sep)) {
          return req.abort();
        }
        try {
          const data = await fs.readFile(local);
          const ext = path.extname(local).toLowerCase();
          return req.fulfill({ contentType: MIME_TYPES[ext] || 'application/octet-stream', body: data });
        } catch {
          return req.abort();
        }
      }
      return req.abort();
    });

    await page.addInitScript({
      content: `globalThis.__qaVerifyHelpers = {
        isAutoAnimalEarBox: ${isAutoAnimalEarBox.toString()},
        computeAdaptiveHeadFrame: ${computeAdaptiveHeadFrame.toString()},
        findAnteriorChin: ${findAnteriorChin.toString()},
        animalEarPattern: ${JSON.stringify(ANIMAL_EAR_RE.source)},
        animalEarFlags: ${JSON.stringify(ANIMAL_EAR_RE.flags)}
      };`,
    });
    await page.goto(rootOrigin + '/');

    let evalTimer;
    const result = await Promise.race([
      page.evaluate(
      async ({ requestedModes, usedAll, explicitVrmModes, hasVrma, headOnlyPortrait, headFrameMode, hairSegmentList, software }) => {
        const {
          isAutoAnimalEarBox,
          computeAdaptiveHeadFrame,
          findAnteriorChin,
          animalEarPattern,
          animalEarFlags,
        } = globalThis.__qaVerifyHelpers;
        const animalEarRe = new RegExp(animalEarPattern, animalEarFlags);
        const THREE = await import('three');
        const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
        const { RoomEnvironment } = await import('three/addons/environments/RoomEnvironment.js');
        const { VRMLoaderPlugin, VRMUtils } = await import('@pixiv/three-vrm');
        const { VRMAnimationLoaderPlugin, createVRMAnimationClip } = await import('@pixiv/three-vrm-animation');
        const { bindMToonTangents } = await import('/mtoon_tangents.mjs');

        const REQUIRED_54_HUMANOID_BONES = [
          'hips', 'spine', 'chest', 'upperChest', 'neck', 'head',
          'leftEye', 'rightEye',
          'leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand',
          'rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand',
          'leftThumbMetacarpal', 'leftThumbProximal', 'leftThumbDistal',
          'leftIndexProximal', 'leftIndexIntermediate', 'leftIndexDistal',
          'leftMiddleProximal', 'leftMiddleIntermediate', 'leftMiddleDistal',
          'leftRingProximal', 'leftRingIntermediate', 'leftRingDistal',
          'leftLittleProximal', 'leftLittleIntermediate', 'leftLittleDistal',
          'rightThumbMetacarpal', 'rightThumbProximal', 'rightThumbDistal',
          'rightIndexProximal', 'rightIndexIntermediate', 'rightIndexDistal',
          'rightMiddleProximal', 'rightMiddleIntermediate', 'rightMiddleDistal',
          'rightRingProximal', 'rightRingIntermediate', 'rightRingDistal',
          'rightLittleProximal', 'rightLittleIntermediate', 'rightLittleDistal',
          'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'leftToes',
          'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 'rightToes',
        ];
        const REQUIRED_PRESET_EXPRESSIONS = [
          'neutral', 'aa', 'ih', 'ou', 'ee', 'oh',
          'blink', 'blinkLeft', 'blinkRight',
          'happy', 'angry', 'sad', 'relaxed', 'surprised',
        ];
        const REQUIRED_CUSTOM_EXPRESSIONS = [
          'blink_smile', 'blink_smile_L', 'blink_smile_R',
          'happy_eye', 'angry_eye', 'sad_eye', 'relaxed_eye', 'surprised_eye',
          'happy_mouth', 'angry_mouth', 'sad_mouth', 'relaxed_mouth', 'surprised_mouth',
          'brow_happy', 'brow_angry', 'brow_sad', 'brow_relaxed', 'brow_surprised',
        ];
        const GAZE_NAMES = ['lookUp', 'lookDown', 'lookLeft', 'lookRight'];

        const localWarnings = [];
        const localErrors = [];
        let contextLost = false;

        const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.03;
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        renderer.domElement.addEventListener('webglcontextlost', e => {
          e.preventDefault();
          contextLost = true;
          localErrors.push('WebGL context lost during rendering');
        });
        document.body.appendChild(renderer.domElement);
        const gl = renderer.getContext();
        const debug = software && gl.getExtension('WEBGL_debug_renderer_info');
        const renderDevice = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : null;
        if (software && !renderDevice) {
          localWarnings.push('Requested SwiftShader (--software) but WEBGL_debug_renderer_info was unavailable; could not verify software renderer.');
        } else if (software && !/swiftshader/i.test(renderDevice)) {
          localErrors.push('Requested SwiftShader but Chromium selected a different renderer.');
        }

        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0xe9ecf2);

        const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
        keyLight.position.set(1.5, 2.5, 2.5);
        keyLight.castShadow = true;
        keyLight.shadow.mapSize.set(2048, 2048);
        keyLight.shadow.bias = -0.0001;
        keyLight.shadow.normalBias = 0.0015;
        scene.add(keyLight, keyLight.target);

        const fillLight = new THREE.HemisphereLight(0xdde6ff, 0x6b6065, 0.75);
        scene.add(fillLight);

        const rimLight = new THREE.DirectionalLight(0xfff1e0, 0.0);
        rimLight.position.set(-1.5, 2.0, -2.5);
        scene.add(rimLight, rimLight.target);

        // Provide studio IBL for both VRM (metallic PBR parts) and non-VRM models
        const pmrem = new THREE.PMREMGenerator(renderer);
        const room = new RoomEnvironment();
        const envRT = pmrem.fromScene(room, 0.04);
        scene.environment = envRT.texture;
        scene.environmentIntensity = 0.25;
        room.dispose();
        pmrem.dispose();

        const loader = new GLTFLoader();
        loader.register(parser => new VRMLoaderPlugin(parser));
        loader.register(parser => new VRMAnimationLoaderPlugin(parser));

        const gltf = await loader.loadAsync('/model.vrm');
        const vrm = gltf.userData.vrm || null;
        if (vrm) VRMUtils.rotateVRM0(vrm);
        const rootObj = vrm ? vrm.scene : gltf.scene;

        if (vrm) {
          VRMUtils.combineSkeletons(rootObj);
        }

        const tangentAudit = bindMToonTangents(rootObj);
        if (tangentAudit.missingTangents.length > 0) {
          localErrors.push(`Meshes with normalMap missing tangent attribute: ${tangentAudit.missingTangents.join(', ')}`);
        }
        if (tangentAudit.skippedUnsupported.length > 0) {
          localErrors.push(`Skipped unsupported MToon shader patch on: ${tangentAudit.skippedUnsupported.join(', ')}`);
        }
        if (tangentAudit.repairedTangents > 0) {
          localWarnings.push(`Repaired degenerate/malformed tangent attributes on ${tangentAudit.repairedTangents} mesh(es)`);
        }
        if (tangentAudit.missingMorphTangents?.length > 0) {
          localWarnings.push(`Meshes with morph position targets missing morph tangent targets: ${tangentAudit.missingMorphTangents.join(', ')}`);
        }

        const isOutlineMesh = o => {
          if (o?.isOutline === true) return true;
          if (!o?.material) return false;
          const mats = Array.isArray(o.material) ? o.material : [o.material];
          return mats.length > 0 && mats.every(m => m?.isOutline === true);
        };

        const outlineMeshes = new Set();
        rootObj.traverse(o => {
          if (o.isMesh || o.isSkinnedMesh) o.frustumCulled = false;
          if (!o.isMesh) return;
          if (isOutlineMesh(o)) {
            outlineMeshes.add(o);
            o.castShadow = false;
            o.receiveShadow = false;
          } else {
            o.castShadow = true;
            o.receiveShadow = true;
            if (Array.isArray(o.material)) {
              for (const m of o.material) {
                if (m?.isOutline === true) m.shadowSide = THREE.BackSide;
              }
            }
          }
        });
        scene.add(rootObj);

        rootObj.updateMatrixWorld(true);
        const box = new THREE.Box3().setFromObject(rootObj);
        const size = box.getSize(new THREE.Vector3());
        const boxInvalid =
          box.isEmpty() ||
          !Number.isFinite(box.min.x) || !Number.isFinite(box.min.y) || !Number.isFinite(box.min.z) ||
          !Number.isFinite(box.max.x) || !Number.isFinite(box.max.y) || !Number.isFinite(box.max.z) ||
          !Number.isFinite(size.x) || !Number.isFinite(size.y) || !Number.isFinite(size.z) ||
          size.lengthSq() === 0;
        if (boxInvalid) {
          localErrors.push('Scene has empty or non-finite bounding box (0 visible vertices)');
          box.min.set(-0.5, 0, -0.5);
          box.max.set(0.5, 1, 0.5);
          box.getSize(size);
        }
        const center = box.getCenter(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z, 0.25);
        const spanFull = Math.max(size.x, size.y, size.z) * 1.12;

        keyLight.target.position.copy(center);
        rimLight.target.position.copy(center);
        const sRad = spanFull * 0.6;
        Object.assign(keyLight.shadow.camera, {
          left: -sRad,
          right: sRad,
          top: sRad,
          bottom: -sRad,
          near: Math.max(0.1, maxDim * 0.1),
          far: Math.max(10, maxDim * 10),
        });
        keyLight.shadow.camera.updateProjectionMatrix();

        const getBoneWorld = name => {
          const node = vrm?.humanoid?.getNormalizedBoneNode(name);
          if (!node) return null;
          return node.getWorldPosition(new THREE.Vector3());
        };
        const isValidBonePos = (p, minYFrac = 0.03) => Boolean(
          p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z) &&
          p.y > box.min.y + size.y * minYFrac &&
          p.y <= box.max.y + size.y * 0.15
        );
        const getElevatedBoneWorld = (name, minYFrac = 0.03) => {
          const p = getBoneWorld(name);
          return isValidBonePos(p, minYFrac) ? p : null;
        };
        const headBonePos = getElevatedBoneWorld('head');
        const neckBonePos = getElevatedBoneWorld('neck');
        const leftEyePos = getElevatedBoneWorld('leftEye');
        const rightEyePos = getElevatedBoneWorld('rightEye');
        const leftFootPos = getElevatedBoneWorld('leftFoot', 0.015);
        const rightFootPos = getElevatedBoneWorld('rightFoot', 0.015);
        const leftHandPos = getElevatedBoneWorld('leftHand');
        const leftMidDistPos = getElevatedBoneWorld('leftMiddleDistal') || getElevatedBoneWorld('leftMiddleProximal');

        const origMats = new Map();
        const origVis = new Map();
        const hostMeshes = [];
        rootObj.traverse(obj => {
          if (!obj.isMesh || obj.userData?._helperWire) return;
          hostMeshes.push(obj);
          origMats.set(obj, obj.material);
          origVis.set(obj, obj.visible);
        });

        const normTokens = s => (s || '').replace(/matcap/gi, m => m[0] + 'atcap').replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase();
        const isGenericMeshName = s => !s || /^(?:mesh|geo|prim|primitive|part|sub|submesh|node|obj|outline)(?:[_\-]?\d+)?$/i.test(normTokens(s));

        // Estimate anatomical head height excluding tall hats, bunny ears, halos, and hair spikes
        // so Stage 6 expression tiles never zoom 2.5x too far out and false-fail dead-expression checks.
        const pureFaceMeshBox = new THREE.Box3();
        const nonHairBox = new THREE.Box3();
        const nonFaceHeightRe = /(?:^|[^a-z])(hairs?|hair_?inner|hair_?tails?|bangs|fringe|ahoge|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|braids?|side_?burns?|cheek_?locks?|side_?locks?|fore_?locks?|odangos?|curls?|canopy|strands?|wisps?|cards?|flyaways?|(?:cat|neko|bunny|fox|kitsune|wolf)_?ears?_(?:peaks?|tufts?)|hats?|berets?|helmets?|hoods?|(?<!(?:knee|shoulder|elbow|toe|heel|shoe|boot|hub|end|joint)_)caps?|crowns?|tiaras?|veils?|head_?bands?|hair_?bands?|head_?wear|head_?dress(?:es)?|head_?scar(?:f|ves)|head_?wraps?|head_?gear|head_?pieces?|head_?phones?|head_?sets?|head_?ribbons?|head_?bows?|head_?ornaments?|face_?masks?|glasses|goggles|eye_?wear|eye_?patch(?:es)?|hair_?pins?|hair_?clips?|tie_?cuffs?|bonnets?|beanies?|turbans?|visors?|horns?|antlers?|halos?|(?:animal|kemono|kemonomimi|bunny|rabbit|cat|neko|fox|kitsune|wolf|dog|inu|bear|mouse|sheep|goat|deer|elf|demon|lop|floppy|droop)_?ears?)(?:[^a-z]|$)/i;
        const bodyGarmentMeshRe = /(?:^|[^a-z])(?:body|base_?body|torso|waist|hips?|pelvis|chest|arms?|fore_?arms?|hands?|legs?|thighs?|calves|feet|foot|toes?|(?<!head_)dress(?:es)?|shirts?|over_?shirts?|under_?shirts?|blouses?|sleeves?|jackets?|coats?|blazers?|cardigans?|tunics?|vests?|sweaters?|hoodies?|skirts?|mini_?skirts?|over_?skirts?|pants|trousers?|shorts|(?<!(?:foot|chin|jaw|lip|eye|neck|palm|sole|ear)_)bottoms?|outer_?wear|under_?wear|garments?|cloth(?:ing|es)?|outfit|costume|(?<!head_)scarf|(?<!head_)scarves|shawls?|capes?|cloaks?|ponchos?|sash(?:es)?|belts?|corsets?|aprons?|kimonos?|hakamas?|obis?|bodice|bikini|lingerie|robes?|suits?|body_?suits?|swim_?suits?|uniforms?|stockings?|tights|socks?|leggings?|leg_?warmers?|arm_?warmers?|shoes?|boots?|loafers?|sneakers?|sandals?|heels?|slippers?|clogs?|foot_?wear|gloves?|mittens?|armor|armour|pauldrons?|bracers?|harness(?:es)?)(?:[^a-z]|$)/i;
        const bareTopGarmentRe = /^(?:(?:mat|material|mtl)_)?(?:top|tops|tank_?top|crop_?top|tube_?top|halter_?top|bikini_?top|shirt_?top|top_?wear)(?:_\d+)?$/i;
        const isPureFaceToken = s =>
          (s.includes('face') || (s.includes('head') && !s.includes('band') && !s.includes('phone') && !s.includes('set') && !s.includes('wear') && !s.includes('dress') && !s.includes('scarf') && !/(?:^|[^a-z])(?:head_?wraps?|head_?gear|head_?pieces?)(?:[^a-z]|$)/i.test(s))) &&
          !nonFaceHeightRe.test(s);
        const isBodyGarmentToken = s => bodyGarmentMeshRe.test(s) || bareTopGarmentRe.test(s);
        let hasBodyMesh = false;
        for (const obj of hostMeshes) {
          if (outlineMeshes.has(obj) || obj.visible === false) continue;
          const lowN = normTokens(obj.name);
          const genericMesh = isGenericMeshName(obj.name);
          const matTokens = genericMesh
            ? (Array.isArray(origMats.get(obj)) ? origMats.get(obj) : [origMats.get(obj)])
                .filter(m => m && !m.isOutline)
                .map(m => normTokens(m.name))
                .filter(Boolean)
            : [];
          if (isBodyGarmentToken(lowN) || (genericMesh && matTokens.some(isBodyGarmentToken))) {
            hasBodyMesh = true;
          }
          const isNonFaceHeight = nonFaceHeightRe.test(lowN) || (genericMesh && matTokens.length > 0 && matTokens.every(mn => nonFaceHeightRe.test(mn)));
          if (!isNonFaceHeight) {
            nonHairBox.expandByObject(obj);
          }
          const isPureFace = isPureFaceToken(lowN) || (
            genericMesh &&
            matTokens.some(isPureFaceToken) &&
            !matTokens.some(mn => isBodyGarmentToken(mn) || nonFaceHeightRe.test(mn))
          );
          if (isPureFace) {
            pureFaceMeshBox.expandByObject(obj);
          }
        }
        const pureFaceH = !pureFaceMeshBox.isEmpty() ? (pureFaceMeshBox.max.y - pureFaceMeshBox.min.y) : 0;
        const nonHairH = !nonHairBox.isEmpty() ? (nonHairBox.max.y - nonHairBox.min.y) : 0;
        const hasBodyBone = ['hips', 'spine', 'chest', 'leftUpperLeg', 'rightUpperLeg', 'leftFoot', 'rightFoot']
          .some(b => Boolean(typeof getElevatedBoneWorld === 'function' ? getElevatedBoneWorld(b, b.endsWith('Foot') ? 0.015 : 0.03) : getBoneWorld(b)));
        const hasBodyStructure = hasBodyBone || hasBodyMesh || (nonHairH >= 0.45 && pureFaceH > 0 && nonHairH > pureFaceH * 1.85);
        const eyeMidY = (leftEyePos && rightEyePos) ? (leftEyePos.y + rightEyePos.y) * 0.5 : null;
        const minHeadFloor = Math.min(0.14, size.y * 0.25);
        const maxHeadCap = hasBodyStructure ? (size.y * 0.48) : (size.y * 1.05);
        const maxFallbackHeadCap = hasBodyStructure ? (size.y * 0.36) : (size.y * 1.05);
        const boneFaceH = (eyeMidY != null && (neckBonePos || headBonePos))
          ? Math.max(minHeadFloor, (eyeMidY - (neckBonePos ? neckBonePos.y : headBonePos.y)) * 2.2)
          : 0;
        const rawTopHeadH = headBonePos
          ? Math.max(minHeadFloor, box.max.y - headBonePos.y)
          : Math.max(minHeadFloor, hasBodyStructure ? (size.y * 0.16) : (size.y * 0.90));
        const headHeightEst = pureFaceH >= Math.min(0.10, size.y * 0.12)
          ? Math.max(minHeadFloor, Math.min(maxHeadCap, pureFaceH * 1.12))
          : (boneFaceH >= minHeadFloor
              ? Math.max(minHeadFloor, Math.min(maxHeadCap, boneFaceH))
              : Math.max(minHeadFloor, Math.min(maxFallbackHeadCap, rawTopHeadH)));

        const zPadFace = Math.min(0.03, size.y * 0.02);
        const faceTarget = (() => {
          if (leftEyePos && rightEyePos) {
            return new THREE.Vector3(
              (leftEyePos.x + rightEyePos.x) * 0.5,
              (leftEyePos.y + rightEyePos.y) * 0.5 - headHeightEst * 0.08,
              (leftEyePos.z + rightEyePos.z) * 0.5 + zPadFace * 0.85
            );
          }
          if (!pureFaceMeshBox.isEmpty() && pureFaceH >= Math.min(0.10, size.y * 0.12)) {
            const fc = pureFaceMeshBox.getCenter(new THREE.Vector3());
            return new THREE.Vector3(fc.x, fc.y, pureFaceMeshBox.max.z - pureFaceH * 0.15);
          }
          if (headBonePos) {
            return new THREE.Vector3(
              headBonePos.x,
              headBonePos.y + Math.min(hasBodyStructure ? (size.y * 0.14) : (size.y * 0.50), headHeightEst * 0.38),
              headBonePos.z + zPadFace
            );
          }
          return new THREE.Vector3(center.x, hasBodyStructure ? (box.max.y - size.y * 0.095) : center.y, center.z + zPadFace);
        })();

        const shoeTarget = (() => {
          const fp = leftFootPos && rightFootPos
            ? leftFootPos.clone().add(rightFootPos).multiplyScalar(0.5)
            : (leftFootPos || rightFootPos);
          if (fp) {
            return new THREE.Vector3(fp.x, Math.max(box.min.y + size.y * 0.03, (box.min.y + fp.y) * 0.55), fp.z + zPadFace);
          }
          return new THREE.Vector3(center.x, box.min.y + size.y * 0.06, center.z + zPadFace * 1.3);
        })();

        const handTarget = (() => {
          if (leftHandPos && leftMidDistPos) {
            return leftHandPos.clone().add(leftMidDistPos).multiplyScalar(0.5);
          }
          if (leftHandPos) {
            const scale = Math.max(0.05, size.y / 1.65);
            return new THREE.Vector3(leftHandPos.x + 0.045 * scale, leftHandPos.y - 0.01 * scale, leftHandPos.z);
          }
          return new THREE.Vector3(box.min.x + size.x * 0.90, box.min.y + size.y * 0.78, center.z);
        })();

        const faceDist = Math.max(Math.min(0.32, size.y * 0.45), headHeightEst * 2.25);
        const shoeDist = Math.max(Math.min(0.32, size.y * 0.36), size.y * 0.36);
        const handDist = Math.max(Math.min(0.20, size.y * 0.21), size.y * 0.21);

        const quadWires = [];
        const wireOverlays = [];
        const wireMat = new THREE.LineBasicMaterial({ color: 0x182c38, transparent: true, opacity: 0.62 });
        const clayMat = new THREE.MeshStandardMaterial({
          color: 0xc2c6ce,
          roughness: 0.76,
          metalness: 0.0,
          side: THREE.DoubleSide,
          polygonOffset: true,
          polygonOffsetFactor: 1,
          polygonOffsetUnits: 1,
        });
        const fallbackWireMat = new THREE.MeshBasicMaterial({
          color: 0x182c38,
          wireframe: true,
          transparent: true,
          opacity: 0.45,
          polygonOffset: true,
          polygonOffsetFactor: -1,
          polygonOffsetUnits: -1,
        });

        for (const obj of hostMeshes) {
          if (outlineMeshes.has(obj)) continue;
          let addedQuadWire = false;
          const idxAttr = obj.geometry.index;
          if (idxAttr && idxAttr.count % 6 === 0) {
            try {
              const tri = idxAttr.array;
              const seen = new Set();
              const edges = [];
              let validQuads = true;
              const posCount = Math.max(1, obj.geometry.getAttribute('position')?.count || 1);
              for (let i = 0; i < tri.length; i += 6) {
                const quad = new Set();
                for (let j = 0; j < 6; j++) {
                  const a = tri[i + j];
                  const b = tri[i + (j % 3 === 2 ? j - 2 : j + 1)];
                  const lo = Math.min(a, b);
                  const hi = Math.max(a, b);
                  const key = lo * posCount + hi;
                  if (!quad.delete(key)) quad.add(key);
                }
                if (quad.size !== 4) {
                  validQuads = false;
                  break;
                }
                for (const key of quad) {
                  if (!seen.has(key)) {
                    edges.push(Math.floor(key / posCount), key % posCount);
                    seen.add(key);
                  }
                }
              }
              if (validQuads && edges.length > 0) {
                const g = new THREE.BufferGeometry();
                g.setAttribute('position', obj.geometry.getAttribute('position'));
                g.setIndex(edges);
                const segs = new THREE.LineSegments(g, wireMat);
                segs.userData._helperWire = true;
                segs.frustumCulled = false;
                segs.visible = false;
                obj.add(segs);
                quadWires.push({ host: obj, wire: segs });
                addedQuadWire = true;
              }
            } catch {
              addedQuadWire = false;
            }
          }
          if (!addedQuadWire) {
            let wireMesh;
            if (obj.isSkinnedMesh && obj.skeleton) {
              wireMesh = new THREE.SkinnedMesh(obj.geometry, fallbackWireMat);
              wireMesh.bind(obj.skeleton, obj.bindMatrix);
              wireMesh.morphTargetInfluences = obj.morphTargetInfluences;
              wireMesh.morphTargetDictionary = obj.morphTargetDictionary;
            } else {
              wireMesh = new THREE.Mesh(obj.geometry, fallbackWireMat);
            }
            wireMesh.userData._helperWire = true;
            wireMesh.frustumCulled = false;
            wireMesh.renderOrder = 1;
            wireMesh.visible = false;
            obj.add(wireMesh);
            wireOverlays.push({ host: obj, wire: wireMesh });
          }
        }

        const mixedOutlineInvisible = new THREE.MeshBasicMaterial({ visible: false });
        let outlineHidden = false;
        function setOutlineHidden(hidden) {
          outlineHidden = Boolean(hidden);
          for (const o of outlineMeshes) {
            o.visible = hidden ? false : (origVis.get(o) ?? true);
          }
          // Also suppress outline slots inside multi-material meshes when hidden
          for (const [obj, origMat] of origMats.entries()) {
            if (outlineMeshes.has(obj) || !Array.isArray(origMat)) continue;
            if (!origMat.some(m => m?.isOutline === true)) continue;
            if (hidden) {
              obj.material = origMat.map(m => (m?.isOutline === true ? mixedOutlineInvisible : m));
            } else {
              obj.material = origMat;
            }
          }
        }

        let clayWireframeActive = false;
        function setClayMode(enable, wireframe = false) {
          clayWireframeActive = Boolean(enable && wireframe);
          if (clayWireframeActive && vrm) resetPose();
          for (const [obj, mat] of origMats.entries()) {
            if (outlineMeshes.has(obj) || isEyeOverlayObj(obj)) {
              obj.visible = enable ? false : (origVis.get(obj) ?? true);
            } else if (enable && Array.isArray(mat) && mat.some(m => m?.isOutline === true)) {
              obj.material = mat.map(m => (m?.isOutline === true ? mixedOutlineInvisible : clayMat));
            } else {
              obj.material = enable ? clayMat : mat;
            }
          }
          for (const q of quadWires) q.wire.visible = Boolean(enable && wireframe);
          for (const w of wireOverlays) w.wire.visible = Boolean(enable && wireframe);
        }

        const stripOutlineMarkers = s =>
          normTokens(s)
            .replace(/(?:^|[^a-z0-9])(?:mtoon_?outline|inverted_?hull|outline_?hull|ink_?hull|outline|contour)(?:[_\-]?\d+)?(?=$|[^a-z0-9])/gi, ' ')
            .replace(/(?:^|[^a-z0-9])hull(?:[_\-]?\d+)?$/gi, '')
            .replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, '');
        const isGenericOutlineName = s => {
          const low = normTokens(s);
          if (isGenericMeshName(low)) return true;
          const stripped = stripOutlineMarkers(s);
          return !stripped || isGenericMeshName(stripped);
        };
        const genericParentNameRe = /^(?:aux_?scene|scene|root|root_?node|world|armature|skeleton|vrm|avatar|model|character|group|container|empty|head|neck|chest|upper_?chest|spine|hips)(?:[_\-]?\d+)?$/i;
        const explicitNonHairMatRe = /(?:^|[^a-z])(?:body|base_?body|skin|torso|face|eye|eyes|eye_?balls?|iris(?:es)?|pupils?|corneas?|sclera|eye_?shadows?|eye_?liners?|brows?|eye_?brows?|lash(?:es)?|eye_?lash(?:es)?|mouths?|mouth_?inner|teeth|tongue|dress(?:es)?|shirts?|blouses?|skirts?|sleeves?|coats?|jackets?|pants|trousers?|shoes?|boots?|socks?|gloves?|collars?|scarf|scarves|capes?|cloaks?|belts?|armor|armour|head_?phones?|head_?sets?|ear_?rings?|ear_?cuffs?|masks?|glasses|goggles)(?:[^a-z]|$)/i;
        const hairBaseRe = /(?:^|[^a-z])(?:hair_?base|hair_?cap|hair_?crown|hair_?scalp|hair_?whorl|scalp)(?:[^a-z]|$)/i;
        const hairCapRe = /(?:^|[^a-z])(?:hair|hair_?tails?|bangs?|fringe|fore_?locks?|side_?locks?|cheek_?locks?|ahoge|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|braids?|side_?burns?|odangos?)_(?:cap|crown|base|scalp|whorl)(?:[^a-z]|$)/i;
        const hairBasePairRe1 = /(?:^|[^a-z])hair(?:[^a-z]|$)/i;
        const hairBasePairRe2 = /(?:^|[^a-z])(?:cap|crown|base|scalp|whorl)(?:[^a-z]|$)/i;
        const isHairBasePair = s => !/^cap(?:_| |$)/.test(s) && hairBasePairRe1.test(s) && hairBasePairRe2.test(s);
        const explicitHeadwearRe = /(?:^|[^a-z])(hats?|berets?|helmets?|hoods?|head_?wear|head_?dress(?:es)?|head_?scar(?:f|ves)|head_?wraps?|head_?gear|head_?pieces?|head_?bands?|hair_?bands?|bonnets?|beanies?|tiaras?|veils?|turbans?|visors?|halos?)(?:[^a-z]|$)/i;
        const hairBandPairRe1 = /(?:^|[^a-z])(?:hair|head)(?:[^a-z]|$)/i;
        const hairBandPairRe2 = /(?:^|[^a-z])bands?(?:[^a-z]|$)/i;
        const hairBandNonHeadwearExclRe = /(?:^|[^a-z])(?:(?:arm|wrist|hand|leg|thigh|calf|ankle|foot|waist|hip|chest|bust|torso|neck|shoulder|elbow|knee)_?bands?|(?:arm|wrist|leg|thigh|ankle|waist|hip|chest|torso|neck|sleeve|shirt|blouse|jacket|coat|skirt|pants|trousers|vest|sweater|hoodie|corset|apron|sock|stocking|shoe|boot|glove|garment|armor|armour)s?)(?:[^a-z]|$)/i;
        const headwearRe = /(?:^|[^a-z])(hats?|berets?|helmets?|hoods?|(?<!(?:knee|shoulder|elbow|toe|heel|shoe|boot|hub|end|joint)_)caps?|crowns?|tiaras?|veils?|head_?bands?|hair_?bands?|head_?wear|head_?dress(?:es)?|head_?scar(?:f|ves)|head_?wraps?|head_?gear|head_?pieces?|bonnets?|beanies?|turbans?|visors?|halos?)(?:[^a-z]|$)/i;
        const hornAntlerRe = /(?:^|[^a-z])(horns?|antlers?)(?:[^a-z]|$)/i;
        const eyewearRe = /(?:^|[^a-z])(eye_?patch(?:es)?|eye_?wear|sun_?glasses|glasses|goggles|monocles?)(?:[^a-z]|$)/i;
        const garmentBodyRe = /(?:^|[^a-z])(?:shirts?|blouses?|sleeves?|jackets?|coats?|(?<!head_)dress(?:es)?|skirts?|pants|trousers?|vests?|sweaters?|hoodies?|garments?|cloth(?:ing|es)?|(?<!head_)scarf|(?<!head_)scarves|shawls?|capes?|cloaks?|sash(?:es)?|belts?|tassels?|trims?|under_?wear|corsets?|aprons?|kimonos?|obis?|bodice|bikini|lingerie|stockings?|tights?|socks?|leggings?|body_?suits?|suits?|robes?|shoes?|boots?|loafers?|sneakers?|sandals?|heels?|foot_?wear|slippers?|clogs?|gloves?|warmers?|leg_?warmers?|arm_?warmers?|uniforms?|harness(?:es)?|guards?|pads?|pauldrons?|bracers?|armou?r)(?:[^a-z]|$)/i;
        const nonHairTrimMetalRe = /(?:^|[^a-z])(?:gold(?:en)?|silver|brass|bronze|copper|metal(?:lic)?|cord|rope|lace|piping|epaulettes?|embroidery|uniforms?|military)(?:[^a-z]|$)/i;
        const nonHairFacePartRe = /(?:^|[^a-z])(?:eye_?lash(?:es)?|lash(?:es)?|eye_?brows?|brows?|eye_?balls?|corneas?|sclera|iris(?:es)?|pupils?|eye_?shadows?|eye_?liners?|mouths?|mouth_?inner|teeth|tongue|oral|masks?)(?:[^a-z]|$)/i;
        const nonHairParentHostRe = /(?:^|[^a-z])(?:body|skin|face|head_?skin|torso|limbs?|hands?|feet|shoes?|boots?|(?<!head_)dress(?:es)?|skirts?|shirts?|pants|jackets?|coats?|cloth(?:ing|es)?|garments?|eyes?)(?:[^a-z]|$)/i;
        const isNonHairTrim = s =>
          garmentBodyRe.test(s) ||
          (!/(?:^|[^a-z])hairs?(?:[^a-z]|$)/i.test(s) && /(?:^|[^a-z])(?:braids?|fringe)(?:[^a-z]|$)/i.test(s) && nonHairTrimMetalRe.test(s));
        const isClothingTieCuff = s => garmentBodyRe.test(s) && /(?:^|[^a-z])tie_?cuffs?(?:[^a-z]|$)/i.test(s);
        const headHardwareRe = /(?:^|[^a-z])(?:head_?phones?|head_?sets?|face_?masks?|ear_?rings?|ear_?cuffs?)(?:[^a-z]|$)/i;
        const explicitHairStrandRe = /(?:^|[^a-z])(?:curls?|canopy|curtain|ahoge|strands?|wisps?|cards?|locks?|clumps?|tufts?|flyaways?|mane|fore_?locks?)(?:[^a-z]|$)/i;
        const hairAccCompoundRe = /(?:^|[^a-z])(?:hair_?pins?|hair_?clips?|hair_?ribbons?|hair_?bows?|hair_?ties?|hair_?cuffs?|hair_?ornaments?|hair_?scrunchies?|hair_?barrettes?|hair_?combs?|scrunchies?|barrettes?)(?:[^a-z]|$)/i;
        const hairAccPrefixRe = /(?:^|[^a-z])(?:hairs?|heads?|hair_?tails?|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|braids?|bangs?|fringe|fore_?locks?|side_?locks?|cheek_?locks?|ahoge|side_?burns?|odangos?)(?:[^a-z]|$)/i;
        const hairAccSuffixRe = /(?:^|[^a-z])(?:ribbons?|bows?|ties?|cuffs?|tie_?cuffs?|pins?|clips?|ornaments?|scrunchies?|barrettes?|combs?|bells?|flowers?|stars?|charms?|brooch(?:es)?|pearls?|jewels?|jewelry|gems?|accessor(?:y|ies)|acs)(?:[^a-z]|$)/i;
        const isBareTieCuff = s => !garmentBodyRe.test(s) && /(?:^|[^a-z])tie_?cuffs?(?:[^a-z]|$)/i.test(s);
        const isNonContigHairBand = s =>
          !hairBandNonHeadwearExclRe.test(s) &&
          !nonHairFacePartRe.test(s) &&
          !headHardwareRe.test(s) &&
          !eyewearRe.test(s) &&
          hairBandPairRe1.test(s) &&
          hairBandPairRe2.test(s);
        const isExplicitHeadwear = s => explicitHeadwearRe.test(s) || isNonContigHairBand(s);
        const isHairAccTokens = s => {
          if (!s || garmentBodyRe.test(s) || nonHairFacePartRe.test(s)) return false;
          if (hairAccCompoundRe.test(s) || isBareTieCuff(s)) {
            return !explicitHairStrandRe.test(s);
          }
          return (
            !explicitHairStrandRe.test(s) &&
            !isExplicitHeadwear(s) &&
            !headwearRe.test(s) &&
            hairAccPrefixRe.test(s) &&
            hairAccSuffixRe.test(s)
          );
        };
        const isHeadAccTokens = s => headHardwareRe.test(s) || isHairAccTokens(s);
        const hairBaseDynExclRe = /(?:^|[^a-z])(?:front|bangs?|fringe|fore_?locks?|side|cheeks?|side_?locks?|cheek_?locks?|side_?burns?|temples?|back|top|ahoge|peaks?|tufts?|arch(?:es)?|dynamic|inner|cards?|wisps?|flyaways?|strands?|locks?|curls?|clumps?|canopy|curtain|mane|volume|braids?|tails?|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|odangos?|buns?|bob|afro)(?:[^a-z]|$)/i;
        const hairDynStemRe = /(?:^|[^a-z])(?:bangs?|fringe|fore_?locks?|side_?locks?|cheek_?locks?|side_?burns?|ahoge|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|braids?|odangos?|(?:cat|neko|bunny|fox|kitsune|wolf)_?ears?_(?:peaks?|tufts?)|curls?|canopy|curtain|strands?|wisps?|cards?|locks?|clumps?|tufts?|flyaways?|mane)(?:[^a-z]|$)/i;
        const hairCrownDynQualRe = /(?:^|[^a-z])(?:front|side|back|top|cheeks?|temples?|arch(?:es)?|peaks?|tufts?|locks?|strands?|wisps?|cards?|flyaways?|curls?|clumps?|canopy|curtain|mane|volume|bangs?|fringe|fore_?locks?|side_?locks?|cheek_?locks?|side_?burns?|tails?|ahoge|braids?|dynamic|inner|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|odangos?|buns?|bob|afro)(?:[^a-z]|$)/i;
        const hairMeshRe = /(?:^|[^a-z])(hairs?|hair_?inner|hair_?tails?|bangs?|fringe|fore_?locks?|side_?locks?|cheek_?locks?|ahoge|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|braids?|side_?burns?|odangos?|(?:cat|neko|bunny|fox|kitsune|wolf)_?ears?_(?:peaks?|tufts?))(?:[^a-z]|$)/i;
        const headRe = /(?:^|[^a-z])(faces?|heads?|scalp|(?:animal|kemono|kemonomimi|bunny|rabbit|cat|neko|fox|kitsune|wolf|dog|inu|bear|mouse|sheep|goat|deer|elf|demon|lop|floppy|droop)_?ears?|ears?|hairs?|hair_?inner|hair_?tails?|bangs?|fringe|fore_?locks?|side_?locks?|cheek_?locks?|ahoge|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|braids?|side_?burns?|odangos?|(?:cat|neko|bunny|fox|kitsune|wolf)_?ears?_(?:peaks?|tufts?)|eyes?|eye_?balls?|eye_?lids?|lash(?:es)?|eye_?lash(?:es)?|brows?|eye_?brows?|mouths?|mouth_?inner|teeth|tongue|lips?|iris(?:es)?|pupils?|sclera|corneas?|hats?|berets?|helmets?|hoods?|(?<!(?:knee|shoulder|elbow|toe|heel|shoe|boot|hub|end|joint)_)caps?|crowns?|tiaras?|veils?|head_?bands?|hair_?bands?|head_?wear|head_?dress(?:es)?|head_?scar(?:f|ves)|head_?wraps?|head_?gear|head_?pieces?|bonnets?|beanies?|turbans?|visors?|halos?|hair_?pins?|hair_?clips?|face_?masks?|(?<!(?:^|[^a-z])(?:shirts?|blouses?|sleeves?|coats?|jackets?|dress(?:es)?|skirts?|vests?|pants|trousers?|sweaters?|hoodies?|garments?|cloth(?:ing|es)?|shoes?|boots?|sandals?|heels?|sneakers?|loafers?|footwear|gloves?)(?:[^a-z].*)?)tie_?cuffs?(?!(?:.*[^a-z])?(?:shirts?|blouses?|sleeves?|coats?|jackets?|dress(?:es)?|skirts?|vests?|pants|trousers?|sweaters?|hoodies?|garments?|cloth(?:ing|es)?|shoes?|boots?|sandals?|heels?|sneakers?|loafers?|footwear|gloves?)(?:[^a-z]|$))|(?:hair|head|hair_?tails?|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|bangs?|fringe|ahoge|braids?|side_?burns?|odangos?)(?:_(?:cap|crown|base|scalp|whorl))?[_ ]?(?:ribbons?|bows?|ties?|cuffs?|tie_?cuffs?|ornaments?|scrunchies?|barrettes?|combs?)|ear_?rings?|ear_?cuffs?|head_?phones?|head_?sets?|horns?|antlers?|eye_?patch(?:es)?|eye_?wear|sun_?glasses|glasses|goggles|monocles?)(?:[^a-z]|$)/i;
        const hasHairAccBlocker = s => isHairAccTokens(s) || (!explicitHairStrandRe.test(s) && hairAccSuffixRe.test(s));
        const isHairCrownOrCap = s =>
          !isExplicitHeadwear(s) &&
          !headHardwareRe.test(s) &&
          !nonHairFacePartRe.test(s) &&
          !isNonHairTrim(s) &&
          !hasHairAccBlocker(s) &&
          (
            hairBaseRe.test(s) ||
            hairCapRe.test(s) ||
            isHairBasePair(s) ||
            (/(?:^|[^a-z])hairs?(?:[^a-z]|$)/i.test(s) && hairCrownDynQualRe.test(s)) ||
            hairDynStemRe.test(s)
          );
        const isHairCapOnly = s =>
          isHairCrownOrCap(s) ||
          (
            !isExplicitHeadwear(s) &&
            !headwearRe.test(s) &&
            !headHardwareRe.test(s) &&
            !nonHairFacePartRe.test(s) &&
            !isNonHairTrim(s) &&
            !isHairAccTokens(s) &&
            (hairMeshRe.test(s) || hairCapRe.test(s) || hairBaseRe.test(s))
          );
        const isHeadwearTokens = s => (isExplicitHeadwear(s) || headwearRe.test(s)) && !isHairCapOnly(s);
        const isHairToken = s =>
          !nonHairFacePartRe.test(s) &&
          !isNonHairTrim(s) &&
          !eyewearRe.test(s) &&
          !isHeadAccTokens(s) &&
          !isHeadwearTokens(s) &&
          (isHairCapOnly(s) || hairMeshRe.test(s) || hairCapRe.test(s) || hairBaseRe.test(s));
        const volCoreTokenRe = /(?:^|[^a-z])(?:core|volume|cloud|fluff)(?:[^a-z]|$)/i;
        const volCoreStrictExclRe = /(?:^|[^a-z])(?:collars?|skirts?|coats?|dress(?:es)?|capes?|cloaks?|sleeves?|shirts?|jackets?|blouses?|vests?|sweaters?|hoodies?|pants|trousers?|garments?|cloth(?:ing|es)?|shoes?|boots?|socks?|stockings?|tights|gloves?|aprons?|ribbons?|bows?|scarf|scarves|shawls?|belts?|sash(?:es)?|hats?|berets?|helmets?|glasses|wings?|horns?|antlers?|halos?|brows?|eye_?brows?|lash(?:es)?|eye_?lash(?:es)?|body|eyes?|eye_?balls?|corneas?|iris(?:es)?|sclera|mouths?|teeth|tongue|hands?|foot|feet|legs?|arms?|torso|tie_?cuffs?|hair_?pins?|hair_?clips?|hair_?ties?|hair_?ribbons?|hair_?bows?|scrunchies?|barrettes?|head_?bands?|hair_?bands?|head_?dress(?:es)?|head_?scar(?:f|ves)|head_?gear|head_?phones?|head_?sets?|head_?wear|head_?wraps?|head_?pieces?)(?:[^a-z]|$)/i;
        const volCoreAnatQualRe = /(?:^|[^a-z])(?:head|face|neck|shoulders?|chest|waist|hips?|tails?|ears?)(?:[^a-z]|$)/i;
        const isVolCoreNonHairName = s => {
          if (!s) return false;
          if (volCoreStrictExclRe.test(s)) return true;
          if (/(?:^|[^a-z])head(?:[^a-z]|$)/i.test(s) && /(?:^|[^a-z])(?:bands?|gear|dress(?:es)?|scarf|scarves|wraps?|phones?|sets?|wear|pieces?)(?:[^a-z]|$)/i.test(s)) return true;
          if (/(?:^|[^a-z])hair(?:[^a-z]|$)/i.test(s) && /(?:^|[^a-z])(?:bands?|pins?|clips?|ties?|cuffs?)(?:[^a-z]|$)/i.test(s)) return true;
          if (/(?:^|[^a-z])hair(?:[^a-z]|$)/i.test(s)) return false;
          let rem = s;
          if (/(?:^|[^a-z])(?:twin|pony|pig|side)(?:[^a-z]|$)/i.test(s)) {
            rem = rem.replace(/(?:^|[^a-z])tails?(?=[^a-z]|$)/gi, ' ');
          }
          if (/(?:^|[^a-z])(?:peaks?|tufts?)(?:[^a-z]|$)/i.test(s)) {
            rem = rem.replace(/(?:^|[^a-z])ears?(?=[^a-z]|$)/gi, ' ');
          }
          return volCoreAnatQualRe.test(rem);
        };
        const isHairBaseVolName = rawName => {
          const low = normTokens(rawName);
          if (!low || !volCoreTokenRe.test(low)) return false;
          const stripped = low.replace(/(?:^|[^a-z])(?:core|volume|cloud|fluff)(?=[^a-z]|$)/gi, ' ').replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
          return Boolean(stripped) && classifyHairSegment(stripped) === 'base';
        };
        const isVolCoreMatHairObj = (rawName, mats) => {
          const low = normTokens(rawName);
          if (!low || !volCoreTokenRe.test(low)) return false;
          if (isHairBaseVolName(rawName) || isVolCoreNonHairName(low)) return false;
          return mats.some(m => {
            if (!m?.name) return false;
            const ms = classifyHairSegment(m.name);
            return Boolean(ms && ms !== 'base' && isHairToken(normTokens(m.name)));
          });
        };
        const volCoreExplicitDir = low => {
          if (/(?:^|[^a-z])(?:front|bangs?|fringe|fore_?locks?)(?:[^a-z]|$)/i.test(low)) return 'front';
          if (/(?:^|[^a-z])(?:side|cheeks?|side_?locks?|cheek_?locks?|side_?burns?|temples?)(?:[^a-z]|$)/i.test(low)) return 'side';
          if (/(?:^|[^a-z])(?:top|ahoge|peaks?|tufts?|arch(?:es)?)(?:[^a-z]|$)/i.test(low)) return 'top';
          if (/(?:^|[^a-z])(?:back|braids?|pony_?tails?|twin_?tails?|pig_?tails?|odangos?)(?:[^a-z]|$)/i.test(low)) return 'back';
          return null;
        };
        const volCoreSegmentDir = (low, mats = []) => {
          const meshDir = volCoreExplicitDir(low);
          if (meshDir) return meshDir;
          if (Array.isArray(mats)) {
            for (const m of mats) {
              if (!m?.name) continue;
              const mLow = normTokens(m.name);
              const ms = classifyHairSegment(m.name);
              if (!ms || ms === 'base' || !isHairToken(mLow)) continue;
              if (ms !== 'back' || volCoreExplicitDir(mLow) === 'back') return ms;
            }
          }
          return 'back';
        };
        const classifyHairSegment = rawName => {
          const low = normTokens(rawName);
          if (!low) return null;
          if (isHairBaseVolName(rawName)) return 'base';
          const isFusedHairCapTop =
            /(?:^|[^a-z])haircap_top(?:[^a-z]|$)/i.test(rawName || '') &&
            !/(?:^|[^a-z])(?:front|bangs?|fringe|fore_?locks?|side|cheeks?|side_?locks?|cheek_?locks?|side_?burns?|temples?|back|ahoge|peaks?|tufts?|arch(?:es)?|dynamic|inner|cards?|braids?|tails?|odangos?)(?:[^a-z]|$)/i.test(low);
          const isBase =
            !isExplicitHeadwear(low) &&
            !isHeadAccTokens(low) &&
            !nonHairFacePartRe.test(low) &&
            !isNonHairTrim(low) &&
            !hasHairAccBlocker(low) &&
            (hairBaseRe.test(low) || hairCapRe.test(low) || isHairBasePair(low)) &&
            (!hairBaseDynExclRe.test(low) || isFusedHairCapTop);
          if (isBase) return 'base';
          if (isHeadwearTokens(low) || isHairAccTokens(low)) {
            return 'top';
          }
          if (!isHairToken(low)) return null;
          if (/(?:^|[^a-z])(?:front|bangs?|fringe|fore_?locks?)(?:[^a-z]|$)/i.test(low)) return 'front';
          if (/(?:^|[^a-z])(?:side|cheeks?|side_?locks?|cheek_?locks?|side_?burns?|temples?)(?:[^a-z]|$)/i.test(low)) return 'side';
          if (
            /(?:^|[^a-z])(?:top|ahoge|peaks?|tufts?|arch(?:es)?|(?:cat|neko|bunny|fox|kitsune|wolf)_?ears?)(?:[^a-z]|$)/i.test(low) ||
            (/(?:^|[^a-z])crown(?:[^a-z]|$)/i.test(low) && !/(?:^|[^a-z])(?:back|braids?|pony_?tails?|twin_?tails?|pig_?tails?|odangos?)(?:[^a-z]|$)/i.test(low))
          ) {
            return 'top';
          }
          return 'back';
        };
        const getObjHairSegment = obj => {
          const seg = classifyHairSegment(obj.name);
          if (seg) return seg;
          const low = normTokens(obj.name);
          const isOut = outlineMeshes.has(obj);
          const isGeneric = isGenericMeshName(low);
          const rawMats = origMats.has(obj) ? origMats.get(obj) : obj?.material;
          const mats = (Array.isArray(rawMats) ? rawMats : [rawMats]).filter(m => m && (isOut || !m.isOutline));
          if (!isGeneric && !isOut) {
            if (isVolCoreMatHairObj(obj.name, mats)) {
              return volCoreSegmentDir(low, mats);
            }
            return null;
          }
          if (isOut && !isGenericOutlineName(low)) {
            const hostFromSelf = stripOutlineMarkers(obj.name);
            if (hostFromSelf && !isGenericMeshName(hostFromSelf) && !isGenericOutlineName(hostFromSelf)) {
              const hs = classifyHairSegment(hostFromSelf);
              if (hs) return hs;
              if (isVolCoreMatHairObj(hostFromSelf, mats)) {
                return volCoreSegmentDir(normTokens(hostFromSelf), mats);
              }
              return null;
            }
          }
          let matSeg = null;
          let hasExplicitNonHairMat = false;
          for (const m of mats) {
            if (!matSeg) {
              const ms = classifyHairSegment(m.name);
              if (ms) matSeg = ms;
            }
            if (m.name && explicitNonHairMatRe.test(normTokens(m.name))) {
              hasExplicitNonHairMat = true;
            }
          }
          const getParentCombinedMats = () => {
            const pRaw = obj.parent && origMats.has(obj.parent) ? origMats.get(obj.parent) : obj.parent?.material;
            if (!pRaw) return mats;
            const pList = (Array.isArray(pRaw) ? pRaw : [pRaw]).filter(m => m && !m.isOutline);
            return pList.length > 0 ? [...mats, ...pList] : mats;
          };
          if (isOut) {
            if (hasExplicitNonHairMat && !matSeg) return null;
            if (obj.parent?.name) {
              const parentHost = stripOutlineMarkers(obj.parent.name);
              if (
                parentHost &&
                !isGenericMeshName(parentHost) &&
                !isGenericOutlineName(parentHost) &&
                !genericParentNameRe.test(parentHost)
              ) {
                const ps = classifyHairSegment(parentHost);
                if (ps) return ps;
                const pMats = getParentCombinedMats();
                if (isVolCoreMatHairObj(parentHost, pMats)) {
                  return volCoreSegmentDir(normTokens(parentHost), pMats);
                }
                if (
                  nonHairFacePartRe.test(parentHost) ||
                  headHardwareRe.test(parentHost) ||
                  eyewearRe.test(parentHost) ||
                  nonHairParentHostRe.test(parentHost) ||
                  (volCoreTokenRe.test(parentHost) && isVolCoreNonHairName(parentHost))
                ) {
                  return null;
                }
              }
            }
            return matSeg;
          }
          if (matSeg) return matSeg;
          if (!hasExplicitNonHairMat && isGeneric && obj.parent?.name && !isGenericMeshName(normTokens(obj.parent.name))) {
            const ps = classifyHairSegment(obj.parent.name);
            if (ps) return ps;
            const pMats = getParentCombinedMats();
            if (isVolCoreMatHairObj(obj.parent.name, pMats)) {
              return volCoreSegmentDir(normTokens(obj.parent.name), pMats);
            }
          }
          return null;
        };
        const hairSegmentsDetected = { base: [], front: [], side: [], back: [], top: [] };
        const objHairSegMap = new Map();
        for (const obj of hostMeshes) {
          const seg = getObjHairSegment(obj);
          if (seg) {
            objHairSegMap.set(obj, seg);
            if (!outlineMeshes.has(obj) && !hairSegmentsDetected[seg].includes(obj.name)) {
              hairSegmentsDetected[seg].push(obj.name);
            }
          }
        }
        const unfilteredOrigVis = new Map(origVis);
        if (Array.isArray(hairSegmentList)) {
          const allowedSegs = new Set(hairSegmentList);
          for (const obj of hostMeshes) {
            const seg = objHairSegMap.get(obj);
            if (seg && !allowedSegs.has(seg)) {
              origVis.set(obj, false);
              obj.visible = false;
            }
          }
        }
        const isEyeOverlayShell = s => /(?:^|[^a-z])(?:corneas?|eye_?shadows?)(?:[^a-z]|$)/i.test(normTokens(s));
        const isEyeOverlayObj = obj => {
          const low = normTokens(obj?.name);
          if (isEyeOverlayShell(low)) return true;
          if (!isGenericMeshName(low)) return false;
          const rawMat = origMats.has(obj) ? origMats.get(obj) : obj?.material;
          const mats = (Array.isArray(rawMat) ? rawMat : [rawMat]).filter(m => m && !m.isOutline);
          return mats.length > 0 && mats.every(m => isEyeOverlayShell(m.name));
        };
        const LASH_BROW_TOKEN_RE = /(?:^|[^a-z])(?:eye_?lash(?:es)?|lash(?:es)?|eye_?brows?|brows?|eye_?liners?)(?:[^a-z]|$)/i;
        const EYE_TOKEN_RE = /(?:^|[^a-z])(?:eye_?lash(?:es)?|lash(?:es)?|eye_?brows?|brows?|iris(?:es)?|pupils?|sclera|corneas?|eye_?balls?|eye_?lids?|eye_?liners?|eyes?)(?:[^a-z]|$)/i;
        const EYE_EXCLUDE_RE = /(?:^|[^a-z])(?:eye_?patch(?:es)?|eye_?wear|eye_?glass(?:es)?|eye_?shadows?)(?:[^a-z]|$)/i;
        const isLashBrowToken = s => LASH_BROW_TOKEN_RE.test(normTokens(s));
        const isEyeToken = s => {
          const t = normTokens(s);
          return EYE_TOKEN_RE.test(t) && !EYE_EXCLUDE_RE.test(t);
        };
        const isMouthToken = s =>
          s.includes('mouth') || s.includes('teeth') || s.includes('tongue') || /(?:^|[^a-z])lips?(?:[^a-z]|$)/i.test(s);
        const isFaceSkinToken = s =>
          !animalEarRe.test(s) && !hornAntlerRe.test(s) &&
          !isHairToken(s) && !isHeadwearTokens(s) && !eyewearRe.test(s) && !isHeadAccTokens(s) &&
          (s.includes('face') || s.includes('head') || /(?:^|[^a-z])ears?(?:[^a-z]|$)/i.test(s));

        const GARMENT_TOKEN_RE = /(?:^|[^a-z])(dress(?:es)?|robes?|pants|trousers|(?<!(?:foot|chin|jaw|lip|eye|neck|palm|sole|ear)_)bottoms?|vests?|capes?|cloaks?|tights|leggings|stockings?|leg_?warmers?|leg_?wear|arm_?warmers?|armor|armour|sandals?|heels?|slippers?|clogs?|foot_?wear|bikini|sweaters?|hoodies?|coats?|(?:over|under|rain|waist)_?coats?|jackets?|blazers?|cardigans?|tunics?|uniforms?|kimonos?|hakamas?|obis?|corsets?|aprons?|chokers?|sash(?:es)?|shawls?|ponchos?|skirts?|mini_?skirts?|over_?skirts?|pleats?|shirts?|over_?shirts?|under_?shirts?|blouses?|shoes?|sneakers?|boots?|loafers?|soles?|socks?|anklets?|hosiery|panty_?hose|gloves?|mittens?|hats?|berets?|helmets?|hoods?|(?<!(?:knee|shoulder|elbow|toe|heel|shoe|boot|hub|end|joint)_)caps?|crowns?|tiaras?|veils?|head_?bands?|hair_?bands?|head_?wear|bonnets?|beanies?|turbans?|visors?|halos?|head_?phones?|head_?sets?|face_?masks?|ear_?rings?|ear_?cuffs?|hair_?pins?|hair_?clips?|hair_?combs?|tie_?cuffs?|hair_?cuffs?|hair_?ties?|ribbons?|bows?|bow_?ties?|neck_?ties?|scarfs?|scarves|ties?|ornaments?|scrunchies?|barrettes?|collars?|belts?|suspenders?|pouch(?:es)?|bags?|wings?|tails?|glasses|sun_?glasses|goggles|monocles?|eye_?patch(?:es)?|eye_?wear|necklaces?|bracelets?|jewelry|weapons?|charms?|acs|suits?|body_?suits?|swim_?suits?|track_?suits?|jump_?suits?|outer_?wear|outer_?coats?|outer_?jackets?|outer_?layers?|outer_?robes?|bomber|sleeves?|under_?wear|shorts|briefs|boxers?|lingerie|bra|panties|garters?|straps?|zippers?|pockets?|buttons?|buckles?|accessories|outfit|cloth(?:ing|es)?|garments?)(?:[^a-z]|$)/i;
        const GARMENT_TOP_RE = /(?:^|[^a-z])(?:tank_?top|crop_?top|tube_?top|halter_?top|bikini_?top|shirt_?top|top_?wear|tops?)(?:[^a-z]|$)/i;
        const ANATOMY_TOP_GUARD_RE = /(?:^|[^a-z])(hairs?|lash(?:es)?|eye_?lash(?:es)?|brows?|eye_?brows?|heads?|skulls?|lips?|lids?|eye_?lids?|ears?|nose|chin|cheeks?|body|foot|feet|hands?|eyes?|eye_?balls?|corneas?|sclera|iris(?:es)?|pupils?|skin)(?:[^a-z]|$)/i;
        const STRICT_KEEP_RE = /^(?:body(?:_\d+)?|base_?body|body_?skin|skin|face|ears?(?:_[lr])?|mouth(?:_?inner)?|teeth|tongue|eye(?:_?balls?(?:_[lr])?|s|_[lr])?|eye_?lids?|iris(?:es)?|pupils?|sclera|corneas?(?:_[lr])?|eye_?shadows?|brows?|eye_?brows?|lash(?:es)?|eye_?lash(?:es)?|brows?_?lash(?:es)?)$/i;

        function isGarmentName(rawName) {
          const low = normTokens(rawName);
          if (!low || STRICT_KEEP_RE.test(low)) return false;
          if (isHeadAccTokens(low) || isHeadwearTokens(low) || eyewearRe.test(low)) return true;
          // Preserve anatomical eye/lash/brow/skin sub-meshes (e.g. Eye_Outer, Outer_Lash, Lash_Outer, Collar_Skin)
          if (
            /(?:^|[^a-z])(?:eyes?|corneas?|lash(?:es)?|eye_?lash(?:es)?|brows?|eye_?brows?)_(?:outer|inner|wing|upper|lower)(?:[^a-z]|$)/i.test(low) ||
            /(?:^|[^a-z])(?:outer|inner|wing|upper|lower)_(?:eyes?|corneas?|lash(?:es)?|eye_?lash(?:es)?|brows?|eye_?brows?)(?:[^a-z]|$)/i.test(low)
          ) return false;
          if (/(?:^|[^a-z])skin(?:[^a-z]|$)/i.test(low) && !/(?:^|[^a-z])(?:suit|dress|cloth|garment|armor|shoe|boot|glove|sock)(?:[^a-z]|$)/i.test(low)) return false;
          let stripCheck = low
            .replace(/(?:^|[^a-z])(?:hair|hair_?tails?|bangs?|fringe|fore_?locks?|side_?locks?|cheek_?locks?|ahoge|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|braids?|side_?burns?|odangos?)(?:_(?:cap|crown|base|scalp|whorl))+(?=[^a-z]|$)/g, m => m.replace(/(?:_(?:cap|crown|base|scalp|whorl))+$/, ''))
            .replace(/(?:^|[^a-z])(?:hair|pony|twin|pig|side)_?tails?(?=[^a-z]|$)/g, m => m.replace(/_?tails?$/, ''));
          if (isHairToken(low)) stripCheck = stripCheck.replace(/(?:^|[^a-z])(?:tails?|caps?|crowns?|outer|inner)(?=[^a-z]|$)/g, '');
          if (GARMENT_TOKEN_RE.test(stripCheck)) return true;
          if (GARMENT_TOP_RE.test(stripCheck) && !ANATOMY_TOP_GUARD_RE.test(stripCheck) && !isHairToken(low)) return true;
          return false;
        }

        function setStripVisibility(stripClothes) {
          for (const obj of origMats.keys()) {
            if (!stripClothes) {
              obj.visible = origVis.get(obj) ?? true;
              continue;
            }
            if (outlineMeshes.has(obj)) {
              obj.visible = false;
              continue;
            }
            let hide = isGarmentName(obj.name);
            if (!hide) {
              const nameLow = normTokens(obj.name);
              if (isGenericMeshName(nameLow)) {
                const mats = (Array.isArray(origMats.get(obj)) ? origMats.get(obj) : [origMats.get(obj)]).filter(m => m && !m.isOutline);
                hide = mats.some(m => isGarmentName(m.name));
              }
            }
            obj.visible = hide ? false : (origVis.get(obj) ?? true);
          }
        }

        function setLightingPreset(preset) {
          const ls = Math.max(maxDim / 1.65, 0.5);
          keyLight.target.position.copy(center);
          rimLight.target.position.copy(center);
          if (preset === 'front') {
            keyLight.position.set(center.x + 0.8 * ls, center.y + 1.6 * ls, center.z + 2.8 * ls);
            keyLight.intensity = 2.2;
            fillLight.intensity = 0.75;
            rimLight.intensity = 0.25;
          } else if (preset === 'side') {
            keyLight.position.set(center.x + 3.2 * ls, center.y + 1.1 * ls, center.z + 0.2 * ls);
            keyLight.intensity = 2.8;
            fillLight.intensity = 0.35;
            rimLight.intensity = 0.20;
          } else if (preset === 'rim') {
            keyLight.position.set(center.x + 0.3 * ls, center.y + 0.8 * ls, center.z + 2.0 * ls);
            keyLight.intensity = 0.55;
            fillLight.intensity = 0.30;
            rimLight.position.set(center.x - 1.2 * ls, center.y + 1.5 * ls, center.z - 3.0 * ls);
            rimLight.intensity = 3.2;
          }
        }

        function readTilePixels(vx, vy, tileW, tileH) {
          const buf = new Uint8Array(tileW * tileH * 4);
          gl.readPixels(vx, vy, tileW, tileH, gl.RGBA, gl.UNSIGNED_BYTE, buf);
          return buf;
        }

        function analyzeTileBlank(buf, bgHex) {
          const bgR = (bgHex >> 16) & 255;
          const bgG = (bgHex >> 8) & 255;
          const bgB = bgHex & 255;
          let nonBg = 0;
          let minC = 255;
          let maxC = 0;
          for (let i = 0; i < buf.length; i += 16) {
            const r = buf[i], g = buf[i + 1], b = buf[i + 2];
            if (r < minC) minC = r;
            if (g < minC) minC = g;
            if (b < minC) minC = b;
            if (r > maxC) maxC = r;
            if (g > maxC) maxC = g;
            if (b > maxC) maxC = b;
            if (Math.abs(r - bgR) > 6 || Math.abs(g - bgG) > 6 || Math.abs(b - bgB) > 6) {
              nonBg++;
            }
          }
          return { nonBg, contrast: maxC - minC };
        }

        function diffPixelBuffers(bufA, bufB) {
          let sumAbs = 0;
          let maxChannelDiff = 0;
          let changedPixels = 0;
          const totalPixels = bufA.length / 4;
          for (let i = 0; i < bufA.length; i += 4) {
            const dr = Math.abs(bufA[i] - bufB[i]);
            const dg = Math.abs(bufA[i + 1] - bufB[i + 1]);
            const db = Math.abs(bufA[i + 2] - bufB[i + 2]);
            sumAbs += dr + dg + db;
            const m = Math.max(dr, dg, db);
            if (m > maxChannelDiff) maxChannelDiff = m;
            if (m >= 8) changedPixels++;
          }
          return {
            meanAbsDiff: Number((sumAbs / (totalPixels * 3)).toFixed(4)),
            maxChannelDiff,
            changedPixels,
          };
        }

        function extractTileRect(fullBuf, fullW, vx, vy, tileW, tileH) {
          const out = new Uint8Array(tileW * tileH * 4);
          const rowBytes = tileW * 4;
          for (let row = 0; row < tileH; row++) {
            const srcStart = ((vy + row) * fullW + vx) * 4;
            out.set(fullBuf.subarray(srcStart, srcStart + rowBytes), row * rowBytes);
          }
          return out;
        }

        // Hoisted scratch cameras, vectors & grow-only readback buffer reused across all renderGrid/mask passes
        const _rgOrthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 20);
        const _rgPerspCam = new THREE.PerspectiveCamera(38, 1, 0.01, 20);
        const _rgTarget = new THREE.Vector3();
        const _rgPos = new THREE.Vector3();
        const _rgUp = new THREE.Vector3(0, 1, 0);
        const _rgEuler = new THREE.Euler(0, 0, 0, 'YXZ');
        let _rgPixels = null;

        function renderGrid(tiles, tileW, tileH, outputName, gridOpts = {}) {
          if (typeof contextLost !== 'undefined' && contextLost) return null;
          if (!tiles.length) return '';
          const cols = Math.min(tiles.length, tiles.cols || 4);
          const rows = Math.ceil(tiles.length / cols);
          const maxVp = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
          const maxVpDim = (maxVp && maxVp.length >= 2) ? Math.min(maxVp[0], maxVp[1]) : 4096;
          const maxRb = Math.max(1024, Math.min(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) || 4096, gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096, maxVpDim));
          const dpr = renderer.getPixelRatio() || 1;
          let effTileW = tileW;
          let effTileH = tileH;
          if (cols * effTileW > maxRb || rows * effTileH > maxRb) {
            const sc = Math.min(maxRb / Math.max(1, cols * effTileW), maxRb / Math.max(1, rows * effTileH));
            effTileW = Math.max(64, Math.floor(effTileW * sc));
            effTileH = Math.max(64, Math.floor(effTileH * sc));
          }
          const W = cols * effTileW, H = rows * effTileH;
          renderer.setSize(W, H);
          const dbW = gl.drawingBufferWidth || Math.round(W * dpr);
          const dbH = gl.drawingBufferHeight || Math.round(H * dpr);
          const cssW = dbW / dpr;
          const cssH = dbH / dpr;
          if (Math.round(cssW) !== W || Math.round(cssH) !== H) {
            effTileW = Math.max(1, Math.floor(cssW / cols));
            effTileH = Math.max(1, Math.floor(cssH / rows));
          }
          const freezeShadowMap = Boolean(gridOpts.freezeShadowMap) && renderer.shadowMap.enabled;
          const prevShadowAutoUpdate = renderer.shadowMap.autoUpdate;
          if (freezeShadowMap) {
            renderer.shadowMap.autoUpdate = false;
            renderer.shadowMap.needsUpdate = true;
          }
          const tileMeta = [];
          try {
            // Clear full framebuffer before scissored tile rendering so unused bottom-right slots never hold stale pixels
            renderer.setScissorTest(false);
            renderer.setViewport(0, 0, cssW, cssH);
            renderer.setClearColor(0xe9ecf2, 1);
            renderer.clear(true, true, true);
            renderer.setScissorTest(true);
            const aspect = effTileW / Math.max(1, effTileH);
            tiles.forEach((t, idx) => {
              if (typeof contextLost !== 'undefined' && contextLost) return;
              const c = idx % cols;
              const r = Math.floor(idx / cols);
              const vx = c * effTileW;
              const vy = (rows - 1 - r) * effTileH;
              try {
                if (t.setup) t.setup(t);
                if (vrm && !t.skipUpdate && !clayWireframeActive) vrm.update(t.dt ?? 0.016);
                rootObj.updateMatrixWorld(true);
                renderer.setViewport(vx, vy, effTileW, effTileH);
                renderer.setScissor(vx, vy, effTileW, effTileH);
                const bgHex = t.bg ?? 0xe9ecf2;
                scene.background.setHex(bgHex);
                if (t.target) _rgTarget.set(t.target[0], t.target[1], t.target[2]);
                else _rgTarget.copy(center);
                const fovDeg = t.fov ?? 38;
                let dist = t.dist;
                if (dist == null) {
                  const halfTan = Math.tan(THREE.MathUtils.degToRad(fovDeg * 0.5));
                  const fitSpan = Math.max(size.y * 1.12, Math.max(size.x, size.z) * 1.08 / aspect);
                  dist = Math.max(spanFull * 1.45, fitSpan / Math.max(1e-4, 2 * halfTan), Math.min(2.2, size.y * 1.35));
                }
                const yaw = (t.yaw ?? 0) * Math.PI / 180;
                const pitch = (t.pitch ?? 0) * Math.PI / 180;
                _rgEuler.set(-pitch, yaw, 0, 'YXZ');
                _rgPos.set(0, 0, dist).applyEuler(_rgEuler);
                const camFar = Math.max(20, maxDim * 20, dist + maxDim * 10);
                let cam;
                if (t.ortho) {
                  const horizDim = Math.max(size.x, size.z);
                  const autoSpan = Math.max(size.y * 1.12, horizDim * 1.08 * effTileH / effTileW);
                  const halfH = (t.span ?? autoSpan) * 0.5;
                  const halfW = halfH * aspect;
                  _rgOrthoCam.left = -halfW;
                  _rgOrthoCam.right = halfW;
                  _rgOrthoCam.top = halfH;
                  _rgOrthoCam.bottom = -halfH;
                  _rgOrthoCam.near = 0.01;
                  _rgOrthoCam.far = camFar;
                  _rgOrthoCam.updateProjectionMatrix();
                  cam = _rgOrthoCam;
                } else {
                  const camNear = Math.min(0.02, Math.max(0.001, dist * 0.05));
                  _rgPerspCam.fov = fovDeg;
                  _rgPerspCam.aspect = aspect;
                  _rgPerspCam.near = camNear;
                  _rgPerspCam.far = camFar;
                  _rgPerspCam.updateProjectionMatrix();
                  cam = _rgPerspCam;
                }
                cam.up.copy(_rgUp);
                cam.position.copy(_rgTarget).add(_rgPos);
                cam.lookAt(_rgTarget);
                renderer.render(scene, cam);
                tileMeta.push({ idx, vx, vy, bgHex, allowBlank: Boolean(t.allowBlank), onAfterTile: t.onAfterTile });
              } finally {
                if (t.cleanup) t.cleanup();
              }
            });
          } finally {
            renderer.setScissorTest(false);
            if (freezeShadowMap) {
              renderer.shadowMap.autoUpdate = prevShadowAutoUpdate;
            }
          }

          if (typeof contextLost !== 'undefined' && contextLost) return null;

          // Single batched GPU->CPU readPixels for the entire sheet (eliminates N synchronous pipeline flushes!)
          const needRead = tileMeta.some(m => !m.allowBlank || Boolean(m.onAfterTile));
          if (needRead) {
            const needed = dbW * dbH * 4;
            if (!_rgPixels || _rgPixels.length < needed) {
              _rgPixels = new Uint8Array(needed);
            }
            const fullBuf = _rgPixels.length === needed ? _rgPixels : _rgPixels.subarray(0, needed);
            gl.readPixels(0, 0, dbW, dbH, gl.RGBA, gl.UNSIGNED_BYTE, fullBuf);
            for (const m of tileMeta) {
              if (!m.allowBlank || m.onAfterTile) {
                const rx = Math.round(m.vx * dpr);
                const ry = Math.round(m.vy * dpr);
                const rw = Math.max(1, Math.min(dbW - rx, Math.round(effTileW * dpr)));
                const rh = Math.max(1, Math.min(dbH - ry, Math.round(effTileH * dpr)));
                const pxBuf = (tileMeta.length === 1 && rx === 0 && ry === 0 && rw === dbW && rh === dbH && !m.onAfterTile)
                  ? fullBuf
                  : extractTileRect(fullBuf, dbW, rx, ry, rw, rh);
                if (!m.allowBlank) {
                  const stats = analyzeTileBlank(pxBuf, m.bgHex);
                  if (stats.nonBg < 4 && stats.contrast < 4) {
                    localErrors.push(`Blank frame detected in "${outputName}" tile ${m.idx}`);
                  }
                }
                if (m.onAfterTile) m.onAfterTile(pxBuf);
              }
            }
          }
          if (gridOpts.skipEncode) return null;
          return renderer.domElement.toDataURL('image/png').split(',')[1];
        }

        const gazeTargetObj = new THREE.Object3D();
        scene.add(gazeTargetObj);

        function resetPose() {
          if (!vrm) return;
          if (vrm.humanoid) vrm.humanoid.resetNormalizedPose();
          if (vrm.expressionManager) vrm.expressionManager.resetValues();
          if (vrm.lookAt) {
            vrm.lookAt.autoUpdate = false;
            vrm.lookAt.target = null;
            if (typeof vrm.lookAt.reset === 'function') {
              vrm.lookAt.reset();
            } else if (vrm.lookAt.applier && typeof vrm.lookAt.applier.applyYawPitch === 'function') {
              vrm.lookAt.applier.applyYawPitch(0, 0);
            }
          }
          vrm.update(0);
          vrm.springBoneManager?.reset();
          rootObj.updateMatrixWorld(true);
        }

        function rotBone(name, rx, ry, rz) {
          const node = vrm?.humanoid?.getNormalizedBoneNode(name);
          if (node) node.rotation.set(rx * Math.PI / 180, ry * Math.PI / 180, rz * Math.PI / 180);
        }

        // Check VRM-only mode requirements
        let modesToRun = requestedModes;
        if (!vrm) {
          for (const m of explicitVrmModes) {
            localErrors.push(`Mode "${m}" requires a valid VRM model (loaded glTF/GLB has no VRMC_vrm/VRM data)`);
          }
          modesToRun = requestedModes.filter(m => m !== 'rig' && m !== 'expressions' && m !== 'motion');
          if (usedAll) {
            localWarnings.push('Skipped VRM-only modes (rig, expressions, motion) because input model has no VRM data');
          }
        }

        const outputs = {};
        const headCalibration = {};
        let missingBones = [];
        let missingExpressions = [];
        const expressionDeltas = {};
        const overrideChecks = {};

        if (vrm?.humanoid) {
          missingBones = REQUIRED_54_HUMANOID_BONES.filter(b => !vrm.humanoid.getNormalizedBoneNode(b));
        }

        const isFiniteBox3 = b =>
          !b.isEmpty() &&
          Number.isFinite(b.min.x) && Number.isFinite(b.min.y) && Number.isFinite(b.min.z) &&
          Number.isFinite(b.max.x) && Number.isFinite(b.max.y) && Number.isFinite(b.max.z);
        const isEarOnlyToken = s => /(?:^|[^a-z])ears?(?:[^a-z]|$)/i.test(s) || animalEarRe.test(s);
        const pureFaceBox = new THREE.Box3();
        for (const o of hostMeshes) {
          if (outlineMeshes.has(o)) continue;
          const low = normTokens(o.name);
          if (
            (low.includes('face') || (low.includes('head') && !low.includes('hair'))) &&
            !isEarOnlyToken(low) &&
            !hornAntlerRe.test(low) &&
            !isHairToken(low) &&
            !isHeadwearTokens(low) &&
            !eyewearRe.test(low) &&
            !isHeadAccTokens(low)
          ) {
            pureFaceBox.expandByObject(o);
          }
        }
        const autoAnimalEarObjs = new Set();
        if (isFiniteBox3(pureFaceBox)) {
          const pureFaceW = Math.max(1e-4, pureFaceBox.max.x - pureFaceBox.min.x);
          const pureFaceH = Math.max(1e-4, pureFaceBox.max.y - pureFaceBox.min.y);
          const pfBounds = {
            minX: pureFaceBox.min.x,
            maxX: pureFaceBox.max.x,
            minY: pureFaceBox.min.y,
            maxY: pureFaceBox.max.y,
          };
          for (const o of hostMeshes) {
            if (outlineMeshes.has(o)) continue;
            const low = normTokens(o.name);
            if (
              /(?:^|[^a-z])ears?(?:[^a-z]|$)/i.test(low) &&
              !low.includes('face') &&
              !low.includes('head') &&
              !isHairToken(low) &&
              !isHeadwearTokens(low) &&
              !eyewearRe.test(low) &&
              !isHeadAccTokens(low)
            ) {
              const earBox = new THREE.Box3().setFromObject(o);
              if (isFiniteBox3(earBox)) {
                const ebBounds = {
                  minX: earBox.min.x,
                  maxX: earBox.max.x,
                  minY: earBox.min.y,
                  maxY: earBox.max.y,
                };
                if (isAutoAnimalEarBox(ebBounds, pfBounds, pureFaceW, pureFaceH)) {
                  autoAnimalEarObjs.add(o);
                }
              }
            }
          }
        }

        const OBLIQUE_FACE_ANGLES = [
          { yaw: 0, pitch: 35 },
          { yaw: 45, pitch: 35 },
          { yaw: -45, pitch: 35 },
          { yaw: 30, pitch: 45 },
          { yaw: -45, pitch: 45 },
          { yaw: 60, pitch: 35 },
        ];

        try {
        for (const mode of modesToRun) {
          if (mode === 'ortho') {
            const prevShadow = renderer.shadowMap.enabled;
            const prevTM = renderer.toneMapping;
            const prevExposure = renderer.toneMappingExposure;
            const prevKeyIntensity = keyLight.intensity;
            const prevFillIntensity = fillLight.intensity;
            const prevRimIntensity = rimLight.intensity;
            const prevEnv = scene.environment;
            const prevEnvIntensity = scene.environmentIntensity;
            const prevBgHex = scene.background.getHex();

            const headBox = new THREE.Box3();
            const faceBox = new THREE.Box3();
            for (const o of hostMeshes) {
              if (outlineMeshes.has(o)) continue;
              const low = normTokens(o.name);
              if (headRe.test(low) || animalEarRe.test(low) || objHairSegMap.has(o)) headBox.expandByObject(o);
              if (
                (low.includes('face') || (low.includes('head') && !low.includes('hair')) || /(?:^|[^a-z])ears?(?:[^a-z]|$)/i.test(low) || low.includes('mouth') || isEyeToken(low)) &&
                !animalEarRe.test(low) &&
                !hornAntlerRe.test(low) &&
                !autoAnimalEarObjs.has(o) &&
                !isHairToken(low) &&
                !isHeadwearTokens(low) &&
                !eyewearRe.test(low) &&
                !isHeadAccTokens(low)
              ) {
                faceBox.expandByObject(o);
              }
            }
            const headBoxValid = !headBox.isEmpty() && Number.isFinite(headBox.min.x) && Number.isFinite(headBox.min.y) && Number.isFinite(headBox.min.z) && Number.isFinite(headBox.max.x) && Number.isFinite(headBox.max.y) && Number.isFinite(headBox.max.z);
            const faceBoxValid = !faceBox.isEmpty() && Number.isFinite(faceBox.min.x) && Number.isFinite(faceBox.min.y) && Number.isFinite(faceBox.min.z) && Number.isFinite(faceBox.max.x) && Number.isFinite(faceBox.max.y) && Number.isFinite(faceBox.max.z);
            const headTop = !headBoxValid ? box.max.y : headBox.max.y;
            const headMinY = faceBoxValid ? faceBox.min.y : (headTop - Math.min(0.26, size.y * 0.165));
            const rawHeadSpan = Math.max(Math.min(0.05, size.y * 0.12), headTop - headMinY);
            const headSpan = Math.max(Math.min(0.14, size.y * 0.25), Math.min(size.y * 0.75, rawHeadSpan));
            const hCenter = faceBoxValid
              ? faceBox.getCenter(new THREE.Vector3())
              : (!headBoxValid ? center.clone() : headBox.getCenter(new THREE.Vector3()));
            const headW = !headBoxValid ? 0 : (headBox.max.x - headBox.min.x);
            const headD = !headBoxValid ? 0 : (headBox.max.z - headBox.min.z);
            const { frontHeadSpan, sideHeadSpan, headFrameTargetY } = computeAdaptiveHeadFrame({
              headBoxEmpty: !headBoxValid,
              headMinY: !headBoxValid ? headMinY : headBox.min.y,
              headMaxY: !headBoxValid ? headTop : headBox.max.y,
              headW,
              headD,
              headTop,
              headSpan,
              headOnlyPortrait,
              headFrameMode,
            });
            const headCenterZ = !headBoxValid ? hCenter.z : (headBox.min.z + headBox.max.z) * 0.5;
            const sideClipPad = sideHeadSpan * 0.48;
            const sideClipsZ = headBoxValid && (headBox.min.z < hCenter.z - sideClipPad || headBox.max.z > hCenter.z + sideClipPad);
            const sideHeadTargetZ = sideClipsZ ? headCenterZ : hCenter.z;

            let hasAnyBaseTex = false;
            for (const mat of origMats.values()) {
              const arr = Array.isArray(mat) ? mat : [mat];
              if (arr.some(m => m && !m.isOutline && m.map)) {
                hasAnyBaseTex = true;
                break;
              }
            }

            const clayTintMats = new Map();
            const hiddenEyeOverlays = [];
            const semanticMats = [];
            let maskRT = null;
            let invisibleMat = null;
            const isHeadMeshOrMat = o => {
              const on = normTokens(o.name);
              if (headRe.test(on) || objHairSegMap.has(o) || isEyeOverlayObj(o)) return true;
              if (!isGenericMeshName(on)) return false;
              const mats = (Array.isArray(origMats.get(o)) ? origMats.get(o) : [origMats.get(o)]).filter(m => m && !m.isOutline);
              return mats.some(m => headRe.test(normTokens(m.name)));
            };
            const nonHeadMeshes = hostMeshes.filter(o => (origVis.get(o) ?? true) && !isHeadMeshOrMat(o));
            const setHeadOnly = on => {
              if (headOnlyPortrait && headBoxValid) {
                for (const o of nonHeadMeshes) {
                  if (on) {
                    o.visible = false;
                  } else if ((outlineHidden || !hasAnyBaseTex) && outlineMeshes.has(o)) {
                    o.visible = false;
                  } else if (!hasAnyBaseTex && (isEyeOverlayObj(o) || hiddenEyeOverlays.includes(o))) {
                    o.visible = false;
                  } else {
                    o.visible = origVis.get(o) ?? true;
                  }
                }
              }
            };

            const headViews = [
              { side: 'front', yaw: 0, span: frontHeadSpan, tz: hCenter.z },
              { side: 'left', yaw: 90, span: sideHeadSpan, tz: sideHeadTargetZ },
              { side: 'right', yaw: -90, span: sideHeadSpan, tz: sideHeadTargetZ },
              { side: 'back', yaw: 180, span: frontHeadSpan, tz: hCenter.z },
            ];

            // Measure the neutral skin only, excluding eye/mouth primitives and hair.
            // Keep the orthographic camera and all visible color renders unchanged.
            const faceSurfaces = new Set();
            const facePoints = [];
            for (const obj of hostMeshes) {
              if (outlineMeshes.has(obj) || !/^(?:face|head)(?:_?skin)?(?:_?\d+)?$/i.test(normTokens(obj.name))) continue;
              faceSurfaces.add(obj);
              const count = obj.geometry.getAttribute('position')?.count ?? 0;
              for (let i = 0; i < count; i++) {
                facePoints.push(obj.getVertexPosition(i, new THREE.Vector3()).applyMatrix4(obj.matrixWorld));
              }
            }
            const chin = findAnteriorChin(facePoints);
            if (chin) {
              for (const v of headViews) {
                const yaw = v.yaw * Math.PI / 180;
                const x = (chin.x - hCenter.x) * Math.cos(yaw) - (chin.z - v.tz) * Math.sin(yaw);
                const chinX = 0.5 + x / v.span, chinY = 0.5 + (headFrameTargetY - chin.y) / v.span;
                if (chinX > 0 && chinX < 1 && chinY > 0 && chinY < 1) {
                  headCalibration['head_' + v.side] = { chinX, chinY, spanMm: v.span * 1000 };
                }
              }
            }

            try {
              renderer.shadowMap.enabled = false;
              setLightingPreset('front');
              // Neutral un-tonemapped symmetric lighting ONLY during ortho reference-comparison renders
              // (keep total lit-side irradiance <= 0.92 so pale skin/white hair/cloth sRGB >= 225 never clip to #FFFFFF;
              // keep calibrated neutral IBL active so PBR metallic trims don't render jet black — MToon ignores scene.environment)
              renderer.toneMapping = THREE.NoToneMapping;
              renderer.toneMappingExposure = 1.0;
              keyLight.intensity = 0.85;
              fillLight.intensity = 0.58;
              rimLight.intensity = 0.0;
              scene.environment = envRT ? envRT.texture : prevEnv;
              scene.environmentIntensity = 0.30;

              if (!hasAnyBaseTex) {
                setOutlineHidden(true);
                for (const obj of origMats.keys()) {
                  if (outlineMeshes.has(obj)) continue;
                  const low = normTokens(obj.name);
                  if (isEyeOverlayObj(obj)) {
                    obj.visible = false;
                    hiddenEyeOverlays.push(obj);
                    continue;
                  }
                  let col = 0xc5c9d1;
                  if (isHeadwearTokens(low)) col = 0x2b3245;
                  else if (isHeadAccTokens(low) || eyewearRe.test(low)) col = 0x565c6b;
                  else if (isHairToken(low) || objHairSegMap.has(obj)) col = 0x454952;
                  else if (isLashBrowToken(low)) col = 0x22252b;
                  else if (!eyewearRe.test(low) && isEyeToken(low)) col = 0xdce3ee;
                  else if (!autoAnimalEarObjs.has(obj) && !animalEarRe.test(low) && !hornAntlerRe.test(low) && (isFaceSkinToken(low) || low === 'body' || low.startsWith('body_') || low.includes('base_body'))) col = 0xd4d7de;
                  else if (low.includes('shoe') || low.includes('belt') || low.includes('skirt') || low.includes('sock') || /(?:^|[^a-z])high_?heels?(?:[^a-z]|$)/i.test(low)) col = 0x4a4e57;
                  const tintMat = new THREE.MeshStandardMaterial({ color: col, roughness: 0.85, metalness: 0.0, side: THREE.DoubleSide });
                  clayTintMats.set(obj, tintMat);
                  const origMat = origMats.get(obj);
                  obj.material = (Array.isArray(origMat) && origMat.some(m => m?.isOutline))
                    ? origMat.map(m => (m?.isOutline ? mixedOutlineInvisible : tintMat))
                    : tintMat;
                }
              }

              const orthoLightDist = Math.max(4.0, maxDim * 2.5);
              const normalViews = [];
              function renderOrtho(tiles, name) {
                outputs[name] = renderGrid(tiles, 1024, 1024, name);
                // Capture the exact projection used for head_* tiles, including adaptive portrait crops.
                if (!vrm && modesToRun.includes('clay') && name.startsWith('head_')) {
                  normalViews.push([name, _rgOrthoCam.clone()]);
                }
              }
              setHeadOnly(true);
              for (const v of headViews) {
                const rad = v.yaw * Math.PI / 180;
                keyLight.target.position.set(hCenter.x, hCenter.y, v.tz);
                keyLight.position.set(
                  hCenter.x + Math.sin(rad) * orthoLightDist,
                  hCenter.y + 0.35 * maxDim,
                  v.tz + Math.cos(rad) * orthoLightDist
                );
                const tiles = [{
                  yaw: v.yaw,
                  pitch: 0,
                  ortho: true,
                  target: [hCenter.x, headFrameTargetY, v.tz],
                  span: v.span,
                  dist: Math.max(3.0, maxDim * 2.5),
                  bg: 0xe9ecf2,
                }];
                tiles.cols = 1;
                renderOrtho(tiles, `head_${v.side}.png`);
              }
              setHeadOnly(false);

              if (size.y >= 0.05) {
                if (size.y < 0.35) {
                  const warnMsg = `Model height size.y=${size.y.toFixed(3)}m < 0.35m (miniature/chibi or head-only scale); rendering body_* ortho views anyway.`;
                  console.warn(`[verify_avatar] ${warnMsg}`);
                  localWarnings.push(warnMsg);
                }
                const bodyTarget = [center.x, box.min.y + size.y * 0.5, center.z];
                const bodyAngles = [['front', 0], ['left', 90], ['right', -90], ['back', 180]];
                keyLight.target.position.copy(center);
                for (const [side, yaw] of bodyAngles) {
                  const rad = yaw * Math.PI / 180;
                  const horizExtent = Math.abs(yaw) === 90 ? size.z : size.x;
                  const bodySpan = Math.max(size.y, horizExtent) * 1.06;
                  keyLight.position.set(
                    center.x + Math.sin(rad) * orthoLightDist,
                    center.y + 0.35 * maxDim,
                    center.z + Math.cos(rad) * orthoLightDist
                  );
                  const tiles = [{
                    yaw,
                    pitch: 0,
                    ortho: true,
                    target: bodyTarget,
                    span: bodySpan,
                    dist: Math.max(5.0, maxDim * 3.5),
                    bg: 0xe9ecf2,
                  }];
                  tiles.cols = 1;
                  renderOrtho(tiles, `body_${side}.png`);
                }
              } else {
                const warnMsg = `Skipping body_* ortho views because model height size.y=${size.y.toFixed(4)}m < 0.05m (empty/degenerate bounds).`;
                console.warn(`[verify_avatar] ${warnMsg}`);
                localWarnings.push(warnMsg);
              }

              // Restore hidden eye overlays before semantic mask pass (painted Blue [0,0,1] there; finally ensures cleanup on error)
              for (const obj of hiddenEyeOverlays) obj.visible = origVis.get(obj) ?? true;
              hiddenEyeOverlays.length = 0;

              // Render exact 3D semantic ID masks into MSAA-disabled WebGLRenderTarget
              setHeadOnly(true);
              setOutlineHidden(true);
              renderer.toneMapping = THREE.NoToneMapping;
              invisibleMat = new THREE.MeshBasicMaterial({ visible: false });

              const warnedAnimalEarObjs = new Set();
              function makeSemanticMat(origMat, meshName, obj) {
                if (origMat?.isOutline) return invisibleMat;
                const mn = normTokens(origMat?.name);
                const on = normTokens(meshName);
                const combined = `${on} ${mn}`;
                // Skip low-opacity translucent Eye_Shadow overlay in semantic masks so opaque Blue crescents do not distort iris bounds
                if (/(?:^|[^a-z])eye_?shadows?(?:[^a-z]|$)/i.test(combined)) return invisibleMat;
                let rgb = [0.25, 0.25, 0.25];
                const isGenericMesh = isGenericMeshName(on);
                const isHairEarTuft = animalEarRe.test(combined) && (
                  hairMeshRe.test(on)
                  || /(?:^|[^a-z])(?:hair|peaks?|tufts?)(?:[^a-z]|$)/i.test(on)
                );
                const isAnimalEar = !isHairEarTuft && ((obj && autoAnimalEarObjs.has(obj)) || animalEarRe.test(combined));
                const isStandaloneEyeMesh = !isGenericMesh && isEyeToken(on) && !eyewearRe.test(combined);
                const isVolCoreNonHair = volCoreTokenRe.test(on) && isVolCoreNonHairName(on);
                if (eyewearRe.test(combined) || hornAntlerRe.test(combined) || isHeadAccTokens(combined)) rgb = [0.25, 0.25, 0.25];
                else if (isAnimalEar) {
                  rgb = [0.25, 0.25, 0.25];
                  if (obj && autoAnimalEarObjs.has(obj) && !animalEarRe.test(on) && !warnedAnimalEarObjs.has(obj)) {
                    warnedAnimalEarObjs.add(obj);
                    localWarnings.push(
                      `Mesh "${meshName}" geometrically detected as animal/kemonomimi ear and masked neutral grey (not Face Skin); rename to AnimalEar_L/R for explicit semantic tagging.`
                    );
                  }
                }
                // Standalone Brows/Lashes/Eye meshes (including Face_Brow/Face_Lash/Head_Eye) always paint BLUE even when sharing Mat_Hair or Mat_Face_Skin
                else if (isStandaloneEyeMesh) rgb = [0.0, 0.0, 1.0];
                else if (isHairEarTuft) rgb = [1.0, 0.0, 0.0];
                else if (!isGenericMesh && isHeadwearTokens(on)) rgb = [1.0, 0.0, 1.0];
                else if (!isVolCoreNonHair && isHairCapOnly(combined)) rgb = [1.0, 0.0, 0.0];
                else if (isHeadwearTokens(combined)) rgb = [1.0, 0.0, 1.0];
                else if (!isVolCoreNonHair && isHairToken(combined)) rgb = [1.0, 0.0, 0.0];
                else if (!isGenericMesh && !eyewearRe.test(combined) && isMouthToken(on)) rgb = [1.0, 1.0, 0.0];
                else if (!isGenericMesh && isMouthToken(mn)) rgb = [1.0, 1.0, 0.0];
                // Check isEyeToken(mn) before isFaceSkinToken(mn) so Face_Brow/Face_Lash/Head_Iris/Head_Eye paint BLUE
                else if (!isGenericMesh && isEyeToken(mn)) rgb = [0.0, 0.0, 1.0];
                else if (isFaceSkinToken(on) && !isEyeToken(on) && !isMouthToken(on)) rgb = [0.0, 1.0, 0.0];
                else if (isFaceSkinToken(mn) && !isMouthToken(mn) && !isEyeToken(mn)) rgb = [0.0, 1.0, 0.0];
                else if (isEyeToken(combined)) rgb = [0.0, 0.0, 1.0];
                else if (isMouthToken(combined)) rgb = [1.0, 1.0, 0.0];
                else if (isFaceSkinToken(combined)) rgb = [0.0, 1.0, 0.0];

                const col = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.LinearSRGBColorSpace);
                const isCorneaOverlay = /(?:^|[^a-z])corneas?(?:[^a-z]|$)/i.test(combined);
                const hasAlphaCutout = Boolean(
                  origMat && (origMat.map || origMat.alphaMap)
                  && (origMat.alphaTest > 0 || (origMat.transparent && !isCorneaOverlay))
                );
                const mat = new THREE.MeshBasicMaterial({
                  color: col,
                  map: hasAlphaCutout ? origMat.map : null,
                  alphaMap: hasAlphaCutout ? origMat.alphaMap : null,
                  alphaTest: hasAlphaCutout ? (origMat.alphaTest > 0 ? origMat.alphaTest : 0.45) : 0,
                  side: THREE.DoubleSide,
                  toneMapped: false,
                });
                if (hasAlphaCutout && origMat.map) {
                  mat.onBeforeCompile = shader => {
                    shader.fragmentShader = shader.fragmentShader.replace(
                      '#include <map_fragment>',
                      '#ifdef USE_MAP\n\tdiffuseColor.a *= texture2D( map, vMapUv ).a;\n#endif'
                    );
                  };
                  mat.customProgramCacheKey = () => 'semantic-alpha-mask';
                }
                // Classify the recessed neck behind a V-shaped jaw without removing
                // depth or changing the color render, eye, or hair materials.
                if (chin && faceSurfaces.has(obj) && rgb[0] === 0 && rgb[1] === 1) {
                  const compile = mat.onBeforeCompile;
                  const key = mat.customProgramCacheKey();
                  mat.customProgramCacheKey = () => key + '-neck-id';
                  mat.onBeforeCompile = (shader, renderer) => {
                    compile.call(mat, shader, renderer);
                    shader.uniforms.neckRing = { value: new THREE.Vector4(chin.left, chin.right, chin.neckFront, chin.y) };
                    shader.vertexShader = 'varying vec3 faceWorld;\n' + shader.vertexShader.replace(
                      '#include <project_vertex>',
                      '#include <project_vertex>\nfaceWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
                    );
                    shader.fragmentShader = 'varying vec3 faceWorld;\nuniform vec4 neckRing;\n' +
                      shader.fragmentShader.replace('#include <color_fragment>', `
                        #include <color_fragment>
                        bool overRing = faceWorld.x >= neckRing.x && faceWorld.x <= neckRing.y;
                        float aboveChin = faceWorld.y - neckRing.w;
                        if (aboveChin < 0.0 || (overRing && faceWorld.z <= neckRing.z &&
                            aboveChin < 0.2 * (neckRing.y - neckRing.x))) diffuseColor.rgb = vec3(0.25);
                      `);
                  };
                }
                semanticMats.push(mat);
                return mat;
              }

              for (const [obj, origMat] of origMats.entries()) {
                if (outlineMeshes.has(obj)) continue;
                if (Array.isArray(origMat)) obj.material = origMat.map(m => makeSemanticMat(m, obj.name, obj));
                else obj.material = makeSemanticMat(origMat, obj.name, obj);
              }

              const maskW = 1024, maskH = 1024;
              // Explicit NoColorSpace linear RT so LinearSRGB [0.25, 0.25, 0.25] writes exact #404040 bytes
              maskRT = new THREE.WebGLRenderTarget(maskW, maskH, {
                samples: 0,
                colorSpace: THREE.NoColorSpace,
                minFilter: THREE.NearestFilter,
                magFilter: THREE.NearestFilter,
                type: THREE.UnsignedByteType,
                depthBuffer: true,
              });
              const maskCanvas = document.createElement('canvas');
              maskCanvas.width = maskW;
              maskCanvas.height = maskH;
              try {
                const maskCtx = maskCanvas.getContext('2d');
                const imgData = maskCtx.createImageData(maskW, maskH);
                const maskBytes = maskW * maskH * 4;
                if (!_rgPixels || _rgPixels.length < maskBytes) {
                  _rgPixels = new Uint8Array(maskBytes);
                }
                const rawPx = _rgPixels.length === maskBytes ? _rgPixels : _rgPixels.subarray(0, maskBytes);

                function captureData(camera, name, advisory = false) {
                  scene.background.setHex(0x000000);
                  renderer.setRenderTarget(maskRT);
                  renderer.setScissorTest(false);
                  renderer.setViewport(0, 0, maskW, maskH);
                  renderer.clear();
                  renderer.render(scene, camera);
                  renderer.readRenderTargetPixels(maskRT, 0, 0, maskW, maskH, rawPx);
                  renderer.setRenderTarget(null);
                  if (contextLost) return;
                  if (analyzeTileBlank(rawPx, 0x000000).nonBg < 4) {
                    if (advisory) {
                      localWarnings.push(`Blank clay normals in "${name}", skipping comparison`);
                      return;
                    }
                    localErrors.push(`Blank semantic mask detected in "${name}"`);
                  }
                  const rowBytes = maskW * 4;
                  for (let y = 0; y < maskH; y++) {
                    const srcOff = (maskH - 1 - y) * rowBytes;
                    imgData.data.set(rawPx.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
                  }
                  maskCtx.putImageData(imgData, 0, 0);
                  outputs[name] = maskCanvas.toDataURL('image/png').split(',')[1];
                }

                for (const v of headViews.slice(0, 3)) {
                  if (typeof contextLost !== 'undefined' && contextLost) break;
                  const halfH = v.span * 0.5;
                  const halfW = halfH;
                  const dist = Math.max(3.0, maxDim * 2.5);
                  const camFar = Math.max(20, maxDim * 20, dist + maxDim * 10);
                  _rgOrthoCam.left = -halfW;
                  _rgOrthoCam.right = halfW;
                  _rgOrthoCam.top = halfH;
                  _rgOrthoCam.bottom = -halfH;
                  _rgOrthoCam.near = 0.01;
                  _rgOrthoCam.far = camFar;
                  _rgOrthoCam.updateProjectionMatrix();
                  const rad = v.yaw * Math.PI / 180;
                  _rgTarget.set(hCenter.x, headFrameTargetY, v.tz);
                  _rgPos.set(Math.sin(rad) * dist, 0, Math.cos(rad) * dist);
                  _rgOrthoCam.up.copy(_rgUp);
                  _rgOrthoCam.position.copy(_rgTarget).add(_rgPos);
                  _rgOrthoCam.lookAt(_rgTarget);

                  captureData(_rgOrthoCam, `masks/head_${v.side}.png`);
                }

                if (normalViews.length && !contextLost) {
                  // MeshNormalMaterial encodes interpolated view-space XYZ directly into the linear target.
                  const smooth = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });
                  const flat = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide, flatShading: true });
                  try {
                    for (const [obj, original] of origMats) {
                      const surface = obj.geometry.hasAttribute('normal') ? smooth : flat;
                      const skip = outlineMeshes.has(obj) || isEyeOverlayObj(obj);
                      const material = m => skip || m?.isOutline ? invisibleMat : surface;
                      obj.material = Array.isArray(original) ? original.map(material) : material(original);
                    }
                    for (const [name, camera] of normalViews) {
                      if (contextLost) break;
                      setHeadOnly(name.startsWith('head_'));
                      captureData(camera, 'normals/' + name, true);
                    }
                  } catch (err) {
                    localWarnings.push('Clay normal diagnostics unavailable: ' + err.message);
                  } finally {
                    smooth.dispose();
                    flat.dispose();
                  }
                }
              } finally {
                maskCanvas.width = 0;
                maskCanvas.height = 0;
                try { renderer.setRenderTarget(null); } catch {}
                if (maskRT) {
                  try { maskRT.dispose(); } catch {}
                  maskRT = null;
                }
              }
            } finally {
              try {
                try { renderer.setRenderTarget(null); } catch {}
                for (const [obj, origMat] of origMats.entries()) {
                  obj.material = origMat;
                  obj.visible = origVis.get(obj) ?? true;
                }
                outlineHidden = false;
              } finally {
                for (const m of clayTintMats.values()) { try { m.dispose(); } catch {} }
                clayTintMats.clear();
                for (const m of semanticMats) { try { m.dispose(); } catch {} }
                semanticMats.length = 0;
                if (invisibleMat) { try { invisibleMat.dispose(); } catch {} invisibleMat = null; }
                if (maskRT) { try { maskRT.dispose(); } catch {} maskRT = null; }
                renderer.toneMapping = prevTM;
                renderer.toneMappingExposure = prevExposure;
                renderer.shadowMap.enabled = prevShadow;
                scene.environment = prevEnv;
                scene.environmentIntensity = prevEnvIntensity;
                scene.background.setHex(prevBgHex);
                setLightingPreset('front');
                keyLight.intensity = prevKeyIntensity;
                fillLight.intensity = prevFillIntensity;
                rimLight.intensity = prevRimIntensity;
              }
            }
          } else if (mode === 'hair_segments') {
            const prevShadow = renderer.shadowMap.enabled;
            const prevTM = renderer.toneMapping;
            const prevExposure = renderer.toneMappingExposure;
            const prevKeyIntensity = keyLight.intensity;
            const prevFillIntensity = fillLight.intensity;
            const prevRimIntensity = rimLight.intensity;
            const prevEnv = scene.environment;
            const prevEnvIntensity = scene.environmentIntensity;
            const prevBgHex = scene.background.getHex();

            // Compute pixel-locked head ortho framing from FULL model (consistent across all 4 segments + combined!)
            const segHeadBox = new THREE.Box3();
            const segFaceBox = new THREE.Box3();
            for (const o of hostMeshes) {
              if (outlineMeshes.has(o)) continue;
              const low = normTokens(o.name);
              if (headRe.test(low) || animalEarRe.test(low) || objHairSegMap.has(o)) segHeadBox.expandByObject(o);
              if (
                (low.includes('face') || (low.includes('head') && !low.includes('hair')) || /(?:^|[^a-z])ears?(?:[^a-z]|$)/i.test(low) || low.includes('mouth') || isEyeToken(low)) &&
                !animalEarRe.test(low) && !hornAntlerRe.test(low) &&
                !autoAnimalEarObjs.has(o) &&
                !isHairToken(low) && !isHeadwearTokens(low) && !eyewearRe.test(low) && !isHeadAccTokens(low)
              ) {
                segFaceBox.expandByObject(o);
              }
            }
            const segHeadValid = !segHeadBox.isEmpty() && Number.isFinite(segHeadBox.min.x) && Number.isFinite(segHeadBox.min.y) && Number.isFinite(segHeadBox.min.z) && Number.isFinite(segHeadBox.max.x) && Number.isFinite(segHeadBox.max.y) && Number.isFinite(segHeadBox.max.z);
            const segFaceValid = !segFaceBox.isEmpty() && Number.isFinite(segFaceBox.min.x) && Number.isFinite(segFaceBox.min.y) && Number.isFinite(segFaceBox.min.z) && Number.isFinite(segFaceBox.max.x) && Number.isFinite(segFaceBox.max.y) && Number.isFinite(segFaceBox.max.z);
            const segHeadTop = !segHeadValid ? box.max.y : segHeadBox.max.y;
            const segHeadMinY = segFaceValid ? segFaceBox.min.y : (segHeadTop - Math.min(0.26, size.y * 0.165));
            const segRawSpan = Math.max(Math.min(0.05, size.y * 0.12), segHeadTop - segHeadMinY);
            const segHeadSpan = Math.max(Math.min(0.14, size.y * 0.25), Math.min(size.y * 0.75, segRawSpan));
            const segHCenter = segFaceValid
              ? segFaceBox.getCenter(new THREE.Vector3())
              : (!segHeadValid ? center.clone() : segHeadBox.getCenter(new THREE.Vector3()));
            const segHeadW = !segHeadValid ? 0 : (segHeadBox.max.x - segHeadBox.min.x);
            const segHeadD = !segHeadValid ? 0 : (segHeadBox.max.z - segHeadBox.min.z);
            const {
              frontHeadSpan: segFrontSpan,
              sideHeadSpan: segSideSpan,
              headFrameTargetY: segTargetY,
            } = computeAdaptiveHeadFrame({
              headBoxEmpty: !segHeadValid,
              headMinY: !segHeadValid ? segHeadMinY : segHeadBox.min.y,
              headMaxY: !segHeadValid ? segHeadTop : segHeadBox.max.y,
              headW: segHeadW,
              headD: segHeadD,
              headTop: segHeadTop,
              headSpan: segHeadSpan,
              headOnlyPortrait: true,
              headFrameMode,
            });
            const segHeadCenterZ = !segHeadValid ? segHCenter.z : (segHeadBox.min.z + segHeadBox.max.z) * 0.5;
            const segSideClipPad = segSideSpan * 0.48;
            const segSideTargetZ = (segHeadValid && (segHeadBox.min.z < segHCenter.z - segSideClipPad || segHeadBox.max.z > segHCenter.z + segSideClipPad))
              ? segHeadCenterZ : segHCenter.z;

            let segHasTex = false;
            for (const mat of origMats.values()) {
              const arr = Array.isArray(mat) ? mat : [mat];
              if (arr.some(m => m && !m.isOutline && m.map)) { segHasTex = true; break; }
            }
            const segClayMats = new Map();
            const segColors = {
              base: 0x9aa0ac,
              front: 0x5c7fa3,
              side: 0x9a6585,
              back: 0x6f688a,
              top: 0xb36f5e,
            };
            const isSegHeadObj = o => {
              const on = normTokens(o.name);
              if (headRe.test(on) || objHairSegMap.has(o)) return true;
              if (!isGenericMeshName(on)) return false;
              const mats = (Array.isArray(origMats.get(o)) ? origMats.get(o) : [origMats.get(o)]).filter(m => m && !m.isOutline);
              return mats.some(m => headRe.test(normTokens(m.name)));
            };

            const segRows = [
              { id: 'front', label: '1. FRONT / BANGS (前发/刘海)', allow: new Set(['base', 'front']) },
              { id: 'side',  label: '2. SIDE / CHEEK LOCKS (侧发/颊发)', allow: new Set(['base', 'side']) },
              { id: 'back',  label: '3. BACK HAIR (后发)', allow: new Set(['base', 'back']) },
              { id: 'top',   label: '4. TOP / AHOGE / CROWN / HEADWEAR (呆毛/发峰/头饰)', allow: new Set(['base', 'top']) },
              { id: 'all',   label: '5. ALL 4 SEGMENTS COMBINED (完整合并)', allow: new Set(['base', 'front', 'side', 'back', 'top']) },
            ];
            const segViews = [
              { side: 'front', yaw: 0, span: segFrontSpan, tz: segHCenter.z },
              { side: 'left',  yaw: 90, span: segSideSpan, tz: segSideTargetZ },
              { side: 'right', yaw: -90, span: segSideSpan, tz: segSideTargetZ },
              { side: 'back',  yaw: 180, span: segFrontSpan, tz: segHCenter.z },
            ];

            try {
              resetPose();
              renderer.shadowMap.enabled = false;
              setLightingPreset('front');
              renderer.toneMapping = THREE.NoToneMapping;
              renderer.toneMappingExposure = 1.0;
              keyLight.intensity = 0.85;
              fillLight.intensity = 0.58;
              rimLight.intensity = 0.0;
              scene.environment = envRT ? envRT.texture : prevEnv;
              scene.environmentIntensity = 0.30;

              if (!segHasTex) {
                setOutlineHidden(true);
                for (const obj of hostMeshes) {
                  if (outlineMeshes.has(obj)) continue;
                  const low = normTokens(obj.name);
                  if (isEyeOverlayObj(obj)) continue;
                  const seg = objHairSegMap.get(obj);
                  let col = 0xc5c9d1;
                  if (seg) col = segColors[seg] ?? 0x5c6270;
                  else if (isLashBrowToken(low)) col = 0x22252b;
                  else if (!eyewearRe.test(low) && isEyeToken(low)) col = 0xdce3ee;
                  else if (isFaceSkinToken(low)) col = 0xe3d6d2;
                  const tintMat = new THREE.MeshStandardMaterial({ color: col, roughness: 0.82, metalness: 0.0, side: THREE.DoubleSide });
                  segClayMats.set(obj, tintMat);
                  const origMat = origMats.get(obj);
                  obj.material = (Array.isArray(origMat) && origMat.some(m => m?.isOutline))
                    ? origMat.map(m => (m?.isOutline ? mixedOutlineInvisible : tintMat))
                    : tintMat;
                }
              }

              const tileW = 512, tileH = 512, barH = 34;
              const sheetW = tileW * 4;
              const sheetH = segRows.length * (tileH + barH);
              const sheetCanvas = document.createElement('canvas');
              sheetCanvas.width = sheetW;
              sheetCanvas.height = sheetH;
              const sCtx = sheetCanvas.getContext('2d');
              sCtx.fillStyle = '#e9ecf2';
              sCtx.fillRect(0, 0, sheetW, sheetH);

              const orthoLightDist = Math.max(4.0, maxDim * 2.5);
              for (let ri = 0; ri < segRows.length; ri++) {
                const row = segRows[ri];
                const y0 = ri * (tileH + barH);
                const meshNames = row.id === 'all'
                  ? [...hairSegmentsDetected.front, ...hairSegmentsDetected.side, ...hairSegmentsDetected.back, ...hairSegmentsDetected.top]
                  : (hairSegmentsDetected[row.id] || []);
                sCtx.fillStyle = '#1f2937';
                sCtx.fillRect(0, y0, sheetW, barH);
                sCtx.fillStyle = '#f8fafc';
                sCtx.font = 'bold 17px "Segoe UI", "Microsoft YaHei", sans-serif';
                const meshSummary = meshNames.length > 0 ? `[${meshNames.join(', ')}]` : '[empty / not split]';
                sCtx.fillText(`${row.label}   ${meshSummary}`, 16, y0 + 23, sheetW - 32);

                // Toggle visibility for this row (keep head/face/eyes + Hair_Base + selected segment(s))
                let hasAnyVisible = false;
                for (const obj of hostMeshes) {
                  if (outlineMeshes.has(obj)) {
                    const seg = objHairSegMap.get(obj);
                    obj.visible = !segHasTex ? false : ((unfilteredOrigVis.get(obj) ?? true) && (!seg || row.allow.has(seg)) && (!headOnlyPortrait || isSegHeadObj(obj)));
                    if (obj.visible) hasAnyVisible = true;
                    continue;
                  }
                  if (!segHasTex && isEyeOverlayObj(obj)) { obj.visible = false; continue; }
                  const seg = objHairSegMap.get(obj);
                  if (seg) {
                    obj.visible = (unfilteredOrigVis.get(obj) ?? true) && row.allow.has(seg);
                  } else {
                    obj.visible = (unfilteredOrigVis.get(obj) ?? true) && (!headOnlyPortrait || isSegHeadObj(obj));
                  }
                  if (obj.visible) hasAnyVisible = true;
                }

                const saveFullRes = row.id !== 'all' && meshNames.length > 0;
                const renderDim = saveFullRes ? 1024 : tileW;
                for (let vi = 0; vi < segViews.length; vi++) {
                  const v = segViews[vi];
                  const rad = v.yaw * Math.PI / 180;
                  keyLight.target.position.set(segHCenter.x, segHCenter.y, v.tz);
                  keyLight.position.set(
                    segHCenter.x + Math.sin(rad) * orthoLightDist,
                    segHCenter.y + 0.35 * maxDim,
                    v.tz + Math.cos(rad) * orthoLightDist
                  );
                  const tiles = [{
                    yaw: v.yaw,
                    pitch: 0,
                    ortho: true,
                    target: [segHCenter.x, segTargetY, v.tz],
                    span: v.span,
                    dist: Math.max(3.0, maxDim * 2.5),
                    bg: 0xe9ecf2,
                    allowBlank: !hasAnyVisible,
                  }];
                  tiles.cols = 1;
                  const b64Tile = renderGrid(
                    tiles,
                    renderDim,
                    renderDim,
                    `hair_segments/${row.id}/head_${v.side}.png`,
                    { skipEncode: !saveFullRes }
                  );
                  if (!(typeof contextLost !== 'undefined' && contextLost)) {
                    sCtx.drawImage(renderer.domElement, vi * tileW, y0 + barH, tileW, tileH);
                  }
                  // Save full-res 1024px per-segment ortho renders for 1:1 concept-art overlay comparison!
                  if (saveFullRes && b64Tile) {
                    outputs[`hair_segments/${row.id}/head_${v.side}.png`] = b64Tile;
                  }
                }
              }
              if (!(typeof contextLost !== 'undefined' && contextLost)) {
                outputs['stage3_hair_segments.png'] = sheetCanvas.toDataURL('image/png').split(',')[1];
              }
              sheetCanvas.width = 0;
              sheetCanvas.height = 0;
            } finally {
              try {
                for (const [obj, origMat] of origMats.entries()) {
                  obj.material = origMat;
                  obj.visible = origVis.get(obj) ?? true;
                }
                outlineHidden = false;
              } finally {
                for (const m of segClayMats.values()) { try { m.dispose(); } catch {} }
                segClayMats.clear();
                renderer.toneMapping = prevTM;
                renderer.toneMappingExposure = prevExposure;
                renderer.shadowMap.enabled = prevShadow;
                scene.environment = prevEnv;
                scene.environmentIntensity = prevEnvIntensity;
                scene.background.setHex(prevBgHex);
                setLightingPreset('front');
                keyLight.intensity = prevKeyIntensity;
                fillLight.intensity = prevFillIntensity;
                rimLight.intensity = prevRimIntensity;
              }
            }
          } else if (mode === 'clay') {
            setLightingPreset('front');
            resetPose();
            const faceDistClay = Math.max(size.y * 0.36, faceDist * 0.85, Math.min(0.38, size.y * 0.45));
            const tiles = [
              { yaw: 0, ortho: true, skipUpdate: true, setup: () => setClayMode(true, false) },
              { yaw: 90, ortho: true, skipUpdate: true, setup: () => setClayMode(true, false) },
              { yaw: 180, ortho: true, skipUpdate: true, setup: () => setClayMode(true, false) },
              { yaw: 35, pitch: 5, ortho: false, skipUpdate: true, setup: () => setClayMode(true, false) },
              { yaw: 0, ortho: true, skipUpdate: true, setup: () => setClayMode(true, true) },
              { yaw: 90, ortho: true, skipUpdate: true, setup: () => setClayMode(true, true) },
              { yaw: 35, pitch: 5, ortho: false, skipUpdate: true, target: [faceTarget.x, faceTarget.y, faceTarget.z], dist: faceDistClay, setup: () => setClayMode(true, false) },
              { yaw: 35, pitch: 5, ortho: false, skipUpdate: true, target: [faceTarget.x, faceTarget.y, faceTarget.z], dist: faceDistClay, setup: () => setClayMode(true, true) },
            ];
            tiles.cols = 4;
            try {
              outputs['stage3_clay_wireframe.png'] = renderGrid(tiles, 640, 820, 'stage3_clay_wireframe.png', { freezeShadowMap: true });
              setClayMode(true, false);
              const obliqueClayTiles = OBLIQUE_FACE_ANGLES.map(a => ({
                yaw: a.yaw,
                pitch: a.pitch,
                ortho: false,
                skipUpdate: true,
                target: [faceTarget.x, faceTarget.y, faceTarget.z],
                dist: faceDist,
              }));
              obliqueClayTiles.cols = 3;
              outputs['stage3_oblique_face.png'] = renderGrid(obliqueClayTiles, 520, 560, 'stage3_oblique_face.png', { freezeShadowMap: true });
            } finally {
              setClayMode(false);
            }
          } else if (mode === 'strip') {
            setLightingPreset('front');
            const tiles = [
              { yaw: 0, ortho: false, setup: () => setStripVisibility(true) },
              { yaw: 90, ortho: false, setup: () => setStripVisibility(true) },
              { yaw: 180, ortho: false, setup: () => setStripVisibility(true) },
              { yaw: 35, pitch: 28, ortho: false, target: [shoeTarget.x, shoeTarget.y, shoeTarget.z], dist: shoeDist, setup: () => setStripVisibility(true) },
            ];
            tiles.cols = 4;
            try {
              outputs['strip_bare_body.png'] = renderGrid(tiles, 640, 860, 'strip_bare_body.png', { freezeShadowMap: true });
            } finally {
              setStripVisibility(false);
            }
          } else if (mode === 'stage4') {
            setLightingPreset('front');
            const orthoTiles = [
              { yaw: 0, ortho: true },
              { yaw: 90, ortho: true },
              { yaw: 180, ortho: true },
              { yaw: -90, ortho: true },
            ];
            orthoTiles.cols = 4;
            outputs['stage4_ortho_turnaround.png'] = renderGrid(orthoTiles, 600, 900, 'stage4_ortho_turnaround.png', { freezeShadowMap: true });

            const perspTiles = [
              { yaw: 0, pitch: 0 },
              { yaw: 35, pitch: 4 },
              { yaw: -35, pitch: 4 },
              { yaw: 180, pitch: 0 },
              { yaw: 25, pitch: 30 },
              { yaw: 25, pitch: -20 },
              { yaw: 20, pitch: 2, target: [faceTarget.x, faceTarget.y, faceTarget.z], dist: faceDist },
              { yaw: 25, pitch: 18, target: [shoeTarget.x, shoeTarget.y, shoeTarget.z], dist: shoeDist },
            ];
            perspTiles.cols = 4;
            outputs['stage4_perspective_angles.png'] = renderGrid(perspTiles, 600, 780, 'stage4_perspective_angles.png', { freezeShadowMap: true });

            const obliqueStage4Tiles = OBLIQUE_FACE_ANGLES.map(a => ({
              yaw: a.yaw,
              pitch: a.pitch,
              skipUpdate: true,
              target: [faceTarget.x, faceTarget.y, faceTarget.z],
              dist: faceDist,
            }));
            obliqueStage4Tiles.cols = 3;
            outputs['stage4_oblique_face.png'] = renderGrid(obliqueStage4Tiles, 520, 560, 'stage4_oblique_face.png', { freezeShadowMap: true });

            const lightTiles = [
              { yaw: 25, pitch: 4, setup: () => setLightingPreset('front') },
              { yaw: 25, pitch: 4, setup: () => setLightingPreset('side') },
              { yaw: 25, pitch: 4, setup: () => setLightingPreset('rim') },
              { yaw: 20, pitch: 2, target: [faceTarget.x, faceTarget.y, faceTarget.z], dist: faceDist, setup: () => setLightingPreset('front') },
              { yaw: 20, pitch: 2, target: [faceTarget.x, faceTarget.y, faceTarget.z], dist: faceDist, setup: () => setLightingPreset('side') },
              { yaw: 20, pitch: 2, target: [faceTarget.x, faceTarget.y, faceTarget.z], dist: faceDist, setup: () => setLightingPreset('rim') },
            ];
            lightTiles.cols = 3;
            outputs['stage4_dynamic_3light.png'] = renderGrid(lightTiles, 640, 760, 'stage4_dynamic_3light.png');
            setLightingPreset('front');

            // Zoomed 6-tile garment detail close-up plate (collar/bow, waist/corset, sleeve cuff, back torso, legs/hem, footwear)
            const hipsBonePos = getElevatedBoneWorld('hips');
            const spineBonePos = getElevatedBoneWorld('spine');
            const chestBonePos = getElevatedBoneWorld('chest');
            const upperChestBonePos = getElevatedBoneWorld('upperChest');
            const leftUpperLegPos = getElevatedBoneWorld('leftUpperLeg');
            const rightUpperLegPos = getElevatedBoneWorld('rightUpperLeg');
            const leftLowerLegPos = getElevatedBoneWorld('leftLowerLeg');
            const rightLowerLegPos = getElevatedBoneWorld('rightLowerLeg');
            const leftLowerArmPos = getElevatedBoneWorld('leftLowerArm');

            const torsoSpanY = (neckBonePos && hipsBonePos && neckBonePos.y > hipsBonePos.y + Math.min(0.05, size.y * 0.08))
              ? (neckBonePos.y - hipsBonePos.y)
              : null;
            const chestY = (upperChestBonePos && neckBonePos)
              ? (0.55 * upperChestBonePos.y + 0.45 * neckBonePos.y)
              : ((chestBonePos && neckBonePos)
                ? (0.45 * chestBonePos.y + 0.55 * neckBonePos.y)
                : (torsoSpanY != null
                  ? (neckBonePos.y - torsoSpanY * 0.22)
                  : (neckBonePos ? (neckBonePos.y - size.y * 0.055) : (box.min.y + size.y * 0.77))));
            const waistY = (hipsBonePos && spineBonePos)
              ? (0.5 * (hipsBonePos.y + spineBonePos.y))
              : (spineBonePos
                ? spineBonePos.y
                : ((hipsBonePos && chestBonePos)
                  ? (hipsBonePos.y + (chestBonePos.y - hipsBonePos.y) * 0.35)
                  : (hipsBonePos ? hipsBonePos.y : (box.min.y + size.y * 0.56))));
            const backTorsoY = (chestBonePos && spineBonePos)
              ? (0.5 * (chestBonePos.y + spineBonePos.y))
              : (chestBonePos
                ? chestBonePos.y
                : (torsoSpanY != null ? (hipsBonePos.y + torsoSpanY * 0.52) : (box.min.y + size.y * 0.62)));
            const upperLegY = (leftUpperLegPos && rightUpperLegPos)
              ? (0.5 * (leftUpperLegPos.y + rightUpperLegPos.y))
              : (leftUpperLegPos?.y ?? rightUpperLegPos?.y ?? null);
            const lowerLegY = (leftLowerLegPos && rightLowerLegPos)
              ? (0.5 * (leftLowerLegPos.y + rightLowerLegPos.y))
              : (leftLowerLegPos?.y ?? rightLowerLegPos?.y ?? null);
            const legsY = (upperLegY != null && lowerLegY != null)
              ? (0.45 * upperLegY + 0.55 * lowerLegY)
              : (lowerLegY != null
                ? lowerLegY
                : (hipsBonePos ? (box.min.y + (hipsBonePos.y - box.min.y) * 0.55) : (box.min.y + size.y * 0.31)));
            const torsoCenterX = hipsBonePos ? hipsBonePos.x : center.x;
            const cuffTarget = (() => {
              const armSpanMinX = Math.max(size.x * 0.08, size.y * 0.06);
              const armBoneValid = p => Boolean(p && Math.abs(p.x - torsoCenterX) >= armSpanMinX);
              if (
                leftLowerArmPos && leftHandPos &&
                (armBoneValid(leftLowerArmPos) || armBoneValid(leftHandPos)) &&
                leftLowerArmPos.distanceTo(leftHandPos) > size.y * 0.03
              ) {
                return leftLowerArmPos.clone().lerp(leftHandPos, 0.58);
              }
              if (leftHandPos && armBoneValid(leftHandPos)) {
                return new THREE.Vector3(leftHandPos.x * 0.85 + torsoCenterX * 0.15, leftHandPos.y, leftHandPos.z);
              }
              // Unrigged fallback: restrict to upper-arm height band away from flared skirts
              let wx = 0, wy = 0, wz = 0, wCnt = 0;
              let sx = 0, sy = 0, sz = 0, cnt = 0;
              const xCutWide = center.x + size.x * 0.28;
              const xCut = center.x + size.x * 0.22;
              const yLo = box.min.y + size.y * 0.58;
              const yHi = neckBonePos ? Math.min(box.min.y + size.y * 0.86, neckBonePos.y) : (box.min.y + size.y * 0.86);
              const vTmp = new THREE.Vector3();
              rootObj.traverse(obj => {
                if (!obj.isMesh || outlineMeshes.has(obj) || obj.userData?._helperWire) return;
                const posAttr = obj.geometry?.attributes?.position;
                if (!posAttr) return;
                const step = Math.max(1, Math.floor(posAttr.count / 1200));
                for (let i = 0; i < posAttr.count; i += step) {
                  vTmp.fromBufferAttribute(posAttr, i).applyMatrix4(obj.matrixWorld);
                  if (!Number.isFinite(vTmp.x) || !Number.isFinite(vTmp.y) || !Number.isFinite(vTmp.z)) continue;
                  if (vTmp.y >= yLo && vTmp.y <= yHi) {
                    if (vTmp.x >= xCutWide) {
                      wx += vTmp.x; wy += vTmp.y; wz += vTmp.z; wCnt++;
                    }
                    if (vTmp.x >= xCut) {
                      sx += vTmp.x; sy += vTmp.y; sz += vTmp.z; cnt++;
                    }
                  }
                }
              });
              if (wCnt >= 10) {
                return new THREE.Vector3(wx / wCnt, wy / wCnt, wz / wCnt);
              }
              if (cnt >= 10) {
                return new THREE.Vector3(sx / cnt, sy / cnt, sz / cnt);
              }
              return new THREE.Vector3(center.x + Math.min(size.x * 0.30, size.y * 0.22), box.min.y + size.y * 0.74, center.z + Math.min(0.02, size.y * 0.015));
            })();
            const torsoRefH = torsoSpanY != null ? Math.min(size.y, torsoSpanY * 2.8) : size.y;
            const legsSpanY = hipsBonePos ? Math.max(Math.min(0.12, size.y * 0.20), hipsBonePos.y - box.min.y) : (size.y * 0.48);
            const zOff = Math.min(0.02, size.y * 0.015);
            const garmentTiles = [
              { yaw: 0,   pitch: 2,  fov: 32, target: [torsoCenterX, chestY, center.z + zOff], dist: Math.max(Math.min(0.28, size.y * 0.34), torsoRefH * 0.34) },
              { yaw: 0,   pitch: 0,  fov: 32, target: [torsoCenterX, waistY, center.z + zOff], dist: Math.max(Math.min(0.30, size.y * 0.42), torsoRefH * 0.42) },
              { yaw: 12,  pitch: 2,  fov: 32, target: [cuffTarget.x, cuffTarget.y, cuffTarget.z], dist: Math.max(Math.min(0.26, size.y * 0.32), torsoRefH * 0.32), allowBlank: false },
              { yaw: 180, pitch: 2,  fov: 32, target: [torsoCenterX, backTorsoY, center.z - zOff], dist: Math.max(Math.min(0.32, size.y * 0.50), torsoRefH * 0.50) },
              { yaw: 8,   pitch: 4,  fov: 32, target: [torsoCenterX, legsY, center.z + zOff], dist: Math.max(Math.min(0.32, size.y * 0.48), legsSpanY * 1.0) },
              { yaw: 22,  pitch: 14, fov: 32, target: [shoeTarget.x, shoeTarget.y + size.y * 0.02, shoeTarget.z], dist: Math.max(Math.min(0.26, size.y * 0.32), shoeDist * 0.90) },
            ];
            garmentTiles.cols = 3;
            outputs['stage4_garment_closeups.png'] = renderGrid(garmentTiles, 640, 640, 'stage4_garment_closeups.png', { freezeShadowMap: true });
          } else if (mode === 'rig') {
            setLightingPreset('front');
            resetPose();
            if (missingBones.length > 0) {
              localErrors.push(`Missing ${missingBones.length}/54 required VRM humanoid bones: ${missingBones.join(', ')}`);
            }
            const hipsNode = vrm.humanoid?.getNormalizedBoneNode('hips');
            const origHipPos = hipsNode ? hipsNode.position.clone() : null;
            const settle = (frames = 45) => {
              for (let k = 0; k < frames; k++) vrm.update(0.016);
            };
            const rigTiles = [
              {
                yaw: 20,
                skipUpdate: true,
                setup: () => {
                  resetPose();
                  rotBone('leftUpperArm', 0, 0, -65);
                  rotBone('rightUpperArm', 0, 0, 65);
                  settle(45);
                },
              },
              {
                yaw: 25,
                skipUpdate: true,
                setup: () => {
                  resetPose();
                  rotBone('leftUpperArm', -30, 0, 55);
                  rotBone('leftLowerArm', 0, -115, 0);
                  rotBone('rightUpperArm', 0, 0, 60);
                  settle(45);
                },
              },
              {
                yaw: 45,
                skipUpdate: true,
                setup: () => {
                  resetPose();
                  rotBone('leftUpperLeg', -88, 0, 0);
                  rotBone('rightUpperLeg', -88, 0, 0);
                  rotBone('leftLowerLeg', 88, 0, 0);
                  rotBone('rightLowerLeg', 88, 0, 0);
                  rotBone('leftUpperArm', 0, -22, -62);
                  rotBone('rightUpperArm', 0, 22, 62);
                  rotBone('leftLowerArm', 0, -45, 0);
                  rotBone('rightLowerArm', 0, 45, 0);
                  settle(45);
                },
              },
              {
                yaw: 0,
                skipUpdate: true,
                setup: () => {
                  resetPose();
                  rotBone('spine', 0, 15, 0);
                  rotBone('chest', 0, 15, 0);
                  rotBone('head', 15, -35, 10);
                  rotBone('leftUpperArm', 0, 0, -60);
                  rotBone('rightUpperArm', 0, 0, 60);
                  settle(45);
                },
              },
              {
                yaw: 18,
                pitch: 12,
                target: [handTarget.x, handTarget.y, handTarget.z],
                dist: handDist,
                skipUpdate: true,
                setup: () => {
                  resetPose();
                  for (const f of ['Index', 'Middle', 'Ring', 'Little']) {
                    rotBone(`left${f}Proximal`, 0, 0, -75);
                    rotBone(`left${f}Intermediate`, 0, 0, -85);
                    rotBone(`left${f}Distal`, 0, 0, -55);
                  }
                  rotBone('leftThumbMetacarpal', 20, 30, -25);
                  rotBone('leftThumbProximal', 10, 35, -35);
                  rotBone('leftThumbDistal', 0, 20, -45);
                  settle(45);
                },
              },
              {
                yaw: 45,
                skipUpdate: true,
                setup: () => {
                  resetPose();
                  setStripVisibility(true);
                  rotBone('leftUpperLeg', -88, 0, 0);
                  rotBone('rightUpperLeg', -88, 0, 0);
                  rotBone('leftLowerLeg', 88, 0, 0);
                  rotBone('rightLowerLeg', 88, 0, 0);
                  rotBone('leftUpperArm', 0, -18, -62);
                  rotBone('rightUpperArm', 0, 18, 62);
                  rotBone('leftLowerArm', 0, -35, 0);
                  rotBone('rightLowerArm', 0, 35, 0);
                  settle(45);
                },
                cleanup: () => setStripVisibility(false),
              },
              {
                yaw: 22,
                skipUpdate: true,
                setup: () => {
                  resetPose();
                  const swayScale = Math.max(0.35, size.y / 1.65);
                  for (let k = 0; k < 48; k++) {
                    const phase = (k + 1) / 48 * Math.PI * 1.5;
                    const sway = Math.sin(phase);
                    if (hipsNode && origHipPos) hipsNode.position.x = origHipPos.x + 0.14 * swayScale * sway;
                    rotBone('hips', 0, 14 * sway, -8 * sway);
                    rotBone('spine', 0, 8 * sway, 5 * sway);
                    rotBone('head', 6, -18 * sway, 8 * sway);
                    rotBone('leftUpperArm', 0, 0, -60);
                    rotBone('rightUpperArm', 0, 0, 60);
                    vrm.update(0.016);
                  }
                },
                cleanup: () => {
                  if (hipsNode && origHipPos) hipsNode.position.copy(origHipPos);
                  resetPose();
                },
              },
              {
                yaw: -72,
                skipUpdate: true,
                setup: () => {
                  resetPose();
                  const swayScale = Math.max(0.35, size.y / 1.65);
                  for (let k = 0; k < 48; k++) {
                    const phase = (k + 1) / 48 * Math.PI * 1.5;
                    const sway = Math.sin(phase);
                    if (hipsNode && origHipPos) hipsNode.position.z = origHipPos.z + 0.12 * swayScale * sway;
                    rotBone('hips', 10 * sway, 0, 0);
                    rotBone('spine', -6 * sway, 0, 0);
                    rotBone('head', -15 * sway, 0, 0);
                    rotBone('leftUpperArm', 0, 0, -60);
                    rotBone('rightUpperArm', 0, 0, 60);
                    vrm.update(0.016);
                  }
                },
                cleanup: () => {
                  if (hipsNode && origHipPos) hipsNode.position.copy(origHipPos);
                  resetPose();
                },
              },
            ];
            rigTiles.cols = 4;
            outputs['stage5_rig_stress.png'] = renderGrid(rigTiles, 600, 780, 'stage5_rig_stress.png');
            if (hipsNode && origHipPos) hipsNode.position.copy(origHipPos);
            resetPose();
          } else if (mode === 'expressions') {
            setLightingPreset('front');
            resetPose();

            const em = vrm.expressionManager;
            const hasExpr = name => Boolean(em?.getExpression(name));
            const lookAtType = gltf?.parser?.json?.extensions?.VRMC_vrm?.lookAt?.type
              || (vrm.lookAt?.applier?.type === 'expression' ? 'expression' : 'bone');
            const missingPresets = REQUIRED_PRESET_EXPRESSIONS.filter(n => !hasExpr(n));
            const missingCustoms = REQUIRED_CUSTOM_EXPRESSIONS.filter(n => !hasExpr(n));
            const missingGaze = (vrm.lookAt && lookAtType !== 'expression') ? [] : GAZE_NAMES.filter(g => !hasExpr(g));
            missingExpressions = [...missingPresets, ...missingCustoms, ...missingGaze];
            if (missingExpressions.length > 0) {
              localErrors.push(`Missing ${missingExpressions.length} required VRM expressions: ${missingExpressions.join(', ')}`);
            }

            const applyGaze = dir => {
              if (vrm.lookAt) {
                const offsets = {
                  lookUp: new THREE.Vector3(0, 1.8, 0.35),
                  lookDown: new THREE.Vector3(0, -1.8, 0.35),
                  lookLeft: new THREE.Vector3(1.8, 0, 0.35),
                  lookRight: new THREE.Vector3(-1.8, 0, 0.35),
                };
                const eyeOrigin = (typeof vrm.lookAt.getLookAtWorldPosition === 'function')
                  ? vrm.lookAt.getLookAtWorldPosition(new THREE.Vector3())
                  : (leftEyePos && rightEyePos
                      ? leftEyePos.clone().add(rightEyePos).multiplyScalar(0.5)
                      : (headBonePos ? headBonePos.clone().add(new THREE.Vector3(0, 0.06, 0)) : faceTarget.clone()));
                const worldTarget = eyeOrigin.clone().add(offsets[dir]);
                // Bind gazeTargetObj with autoUpdate=true so vrm.update(dt) runs expressionManager
                // overrideLookAt='block' BEFORE applying lookAt bone rotations (VRM 1.0 spec order).
                gazeTargetObj.position.copy(worldTarget);
                gazeTargetObj.updateMatrixWorld(true);
                vrm.lookAt.target = gazeTargetObj;
                vrm.lookAt.autoUpdate = true;
              } else if (hasExpr(dir)) {
                em.setValue(dir, 1.0);
              }
            };

            const exprSpecs = [
              { label: 'neutral', yaw: 0, kind: 'neutral', apply: () => {} },
              { label: 'blink@0.25', yaw: 0, kind: 'expr', reqName: 'blink', apply: () => em?.setValue('blink', 0.25) },
              { label: 'blink@0.5', yaw: 0, kind: 'expr', reqName: 'blink', apply: () => em?.setValue('blink', 0.5) },
              { label: 'blink@0.75', yaw: 0, kind: 'expr', reqName: 'blink', apply: () => em?.setValue('blink', 0.75) },
              { label: 'blink@1.0', yaw: 0, kind: 'expr', reqName: 'blink', apply: () => em?.setValue('blink', 1.0) },
              { label: 'blink@1.0(45)', yaw: 45, kind: 'angled', apply: () => em?.setValue('blink', 1.0) },
              { label: 'blink_smile', yaw: 0, kind: 'expr', reqName: 'blink_smile', apply: () => em?.setValue('blink_smile', 1.0) },
              { label: 'blink_smile_L', yaw: 0, kind: 'expr', reqName: 'blink_smile_L', apply: () => em?.setValue('blink_smile_L', 1.0) },

              { label: 'blink_smile_R', yaw: 0, kind: 'expr', reqName: 'blink_smile_R', apply: () => em?.setValue('blink_smile_R', 1.0) },
              { label: 'happy@0.5', yaw: 0, kind: 'expr', reqName: 'happy', apply: () => em?.setValue('happy', 0.5) },
              { label: 'happy@1.0', yaw: 0, kind: 'expr', reqName: 'happy', apply: () => em?.setValue('happy', 1.0) },
              { label: 'happy@1.0(-45)', yaw: -45, kind: 'angled', apply: () => em?.setValue('happy', 1.0) },
              { label: 'happy_eye', yaw: 0, kind: 'expr', reqName: 'happy_eye', apply: () => em?.setValue('happy_eye', 1.0) },
              { label: 'happy_mouth', yaw: 0, kind: 'expr', reqName: 'happy_mouth', apply: () => em?.setValue('happy_mouth', 1.0) },

              { label: 'angry', yaw: 0, kind: 'expr', reqName: 'angry', apply: () => em?.setValue('angry', 1.0) },
              { label: 'angry_eye', yaw: 0, kind: 'expr', reqName: 'angry_eye', apply: () => em?.setValue('angry_eye', 1.0) },
              { label: 'angry_mouth', yaw: 0, kind: 'expr', reqName: 'angry_mouth', apply: () => em?.setValue('angry_mouth', 1.0) },
              { label: 'sad', yaw: 0, kind: 'expr', reqName: 'sad', apply: () => em?.setValue('sad', 1.0) },
              { label: 'sad_eye', yaw: 0, kind: 'expr', reqName: 'sad_eye', apply: () => em?.setValue('sad_eye', 1.0) },
              { label: 'sad_mouth', yaw: 0, kind: 'expr', reqName: 'sad_mouth', apply: () => em?.setValue('sad_mouth', 1.0) },
              { label: 'relaxed', yaw: 0, kind: 'expr', reqName: 'relaxed', apply: () => em?.setValue('relaxed', 1.0) },
              { label: 'relaxed_eye', yaw: 0, kind: 'expr', reqName: 'relaxed_eye', apply: () => em?.setValue('relaxed_eye', 1.0) },
              { label: 'relaxed_mouth', yaw: 0, kind: 'expr', reqName: 'relaxed_mouth', apply: () => em?.setValue('relaxed_mouth', 1.0) },
              { label: 'surprised', yaw: 0, kind: 'expr', reqName: 'surprised', apply: () => em?.setValue('surprised', 1.0) },
              { label: 'surprised_eye', yaw: 0, kind: 'expr', reqName: 'surprised_eye', apply: () => em?.setValue('surprised_eye', 1.0) },
              { label: 'surprised_mouth', yaw: 0, kind: 'expr', reqName: 'surprised_mouth', apply: () => em?.setValue('surprised_mouth', 1.0) },
              { label: 'brow_happy', yaw: 0, kind: 'expr', reqName: 'brow_happy', apply: () => em?.setValue('brow_happy', 1.0) },
              { label: 'brow_angry', yaw: 0, kind: 'expr', reqName: 'brow_angry', apply: () => em?.setValue('brow_angry', 1.0) },
              { label: 'brow_sad', yaw: 0, kind: 'expr', reqName: 'brow_sad', apply: () => em?.setValue('brow_sad', 1.0) },
              { label: 'brow_relaxed', yaw: 0, kind: 'expr', reqName: 'brow_relaxed', apply: () => em?.setValue('brow_relaxed', 1.0) },
              { label: 'brow_surprised', yaw: 0, kind: 'expr', reqName: 'brow_surprised', apply: () => em?.setValue('brow_surprised', 1.0) },
              { label: 'aa', yaw: 0, kind: 'expr', reqName: 'aa', apply: () => em?.setValue('aa', 1.0) },
              { label: 'ih', yaw: 0, kind: 'expr', reqName: 'ih', apply: () => em?.setValue('ih', 1.0) },

              { label: 'ou', yaw: 0, kind: 'expr', reqName: 'ou', apply: () => em?.setValue('ou', 1.0) },
              { label: 'ee', yaw: 0, kind: 'expr', reqName: 'ee', apply: () => em?.setValue('ee', 1.0) },
              { label: 'oh', yaw: 0, kind: 'expr', reqName: 'oh', apply: () => em?.setValue('oh', 1.0) },
              { label: 'aa(45)', yaw: 45, kind: 'angled', apply: () => em?.setValue('aa', 1.0) },
              { label: 'blinkLeft', yaw: 0, kind: 'expr', reqName: 'blinkLeft', apply: () => em?.setValue('blinkLeft', 1.0) },
              { label: 'blinkRight', yaw: 0, kind: 'expr', reqName: 'blinkRight', apply: () => em?.setValue('blinkRight', 1.0) },

              { label: 'lookUp', yaw: 0, kind: 'gaze', reqName: 'lookUp', apply: () => applyGaze('lookUp') },
              { label: 'lookDown', yaw: 0, kind: 'gaze', reqName: 'lookDown', apply: () => applyGaze('lookDown') },
              { label: 'lookLeft', yaw: 0, kind: 'gaze', reqName: 'lookLeft', apply: () => applyGaze('lookLeft') },
              { label: 'lookRight', yaw: 0, kind: 'gaze', reqName: 'lookRight', apply: () => applyGaze('lookRight') },
              {
                label: 'happy+blink',
                yaw: 0,
                kind: 'override',
                apply: () => {
                  em?.setValue('happy', 1.0);
                  em?.setValue('blink', 1.0);
                },
              },
              {
                label: 'happy+lookLeft',
                yaw: 0,
                kind: 'override',
                apply: () => {
                  em?.setValue('happy', 1.0);
                  applyGaze('lookLeft');
                },
              },
              {
                label: 'surprised+aa',
                yaw: 0,
                kind: 'override',
                apply: () => {
                  em?.setValue('surprised', 1.0);
                  em?.setValue('aa', 1.0);
                },
              },
            ];

            const capturedBuffers = new Map();
            const exprTiles = exprSpecs.map(spec => ({
              yaw: spec.yaw,
              pitch: 2,
              target: [faceTarget.x, faceTarget.y, faceTarget.z],
              dist: faceDist,
              setup: () => {
                resetPose();
                spec.apply();
              },
              onAfterTile: pxBuf => {
                if (spec.yaw !== 0 || !pxBuf) return;
                capturedBuffers.set(spec.label, pxBuf);
              },
            }));
            exprTiles.cols = 7;
            outputs['stage6_expressions_sheet.png'] = renderGrid(exprTiles, 480, 520, 'stage6_expressions_sheet.png', { freezeShadowMap: true });
            resetPose();

            const getExpressionMaxMorphDisp = exprName => {
              const expr = em?.getExpression(exprName);
              if (!expr || !Array.isArray(expr.binds)) return 0;
              let maxDisp = 0;
              for (const bind of expr.binds) {
                const w = Math.abs(bind?.weight ?? 1);
                if (w <= 1e-6 || !Array.isArray(bind?.primitives) || typeof bind.index !== 'number') continue;
                for (const mesh of bind.primitives) {
                  const geom = mesh?.geometry;
                  const morphAttr = geom?.morphAttributes?.position?.[bind.index];
                  if (!morphAttr || !mesh.morphTargetInfluences || bind.index < 0 || bind.index >= mesh.morphTargetInfluences.length) continue;
                  const posAttr = !geom.morphTargetsRelative ? geom.getAttribute('position') : null;
                  for (let vi = 0; vi < morphAttr.count; vi++) {
                    let dx = morphAttr.getX(vi);
                    let dy = morphAttr.getY(vi);
                    let dz = morphAttr.getZ(vi);
                    if (posAttr) {
                      dx -= posAttr.getX(vi);
                      dy -= posAttr.getY(vi);
                      dz -= posAttr.getZ(vi);
                    }
                    const d = Math.hypot(dx, dy, dz) * w;
                    if (d > maxDisp) maxDisp = d;
                  }
                }
              }
              return maxDisp;
            };

            const neutralBuf = capturedBuffers.get('neutral');
            if (neutralBuf) {
              for (const spec of exprSpecs) {
                if (spec.yaw !== 0 || spec.kind === 'neutral') continue;
                const buf = capturedBuffers.get(spec.label);
                if (!buf) continue;
                const diff = diffPixelBuffers(neutralBuf, buf);
                const isDefined = spec.kind === 'gaze'
                  ? Boolean((vrm.lookAt && lookAtType !== 'expression') || hasExpr(spec.reqName))
                  : (spec.kind === 'override' ? true : hasExpr(spec.reqName));
                let passed = isDefined ? (diff.meanAbsDiff >= 0.005 || diff.changedPixels >= 12) : false;
                const deltaEntry = { ...diff, defined: isDefined, passed };
                if (isDefined && spec.kind !== 'override' && !passed) {
                  const weightMatch = spec.label.match(/@([\d.]+)/);
                  const tileWeight = weightMatch ? Number(weightMatch[1]) : 1.0;
                  if (spec.reqName && em?.getExpression?.(spec.reqName)?.isBinary === true && tileWeight <= 0.5) {
                    passed = true;
                    deltaEntry.passed = true;
                    deltaEntry.binarySnapZero = true;
                  } else if (/^brow_/.test(spec.reqName || '') || spec.label === 'blink@0.25') {
                    const maxDisp = getExpressionMaxMorphDisp(spec.reqName);
                    deltaEntry.maxMorphDisp = Number(maxDisp.toFixed(6));
                    if (maxDisp > 1e-4) {
                      passed = true;
                      deltaEntry.passed = true;
                      deltaEntry.occludedByHair = true;
                      localWarnings.push(
                        `Expression "${spec.label}" had 0 visible frontal pixel change but non-zero 3D morph displacement (maxDisp=${maxDisp.toFixed(5)} m > 1e-4) — likely occluded by bangs/eyewear or sub-pixel at 25% travel`
                      );
                    }
                  }
                  if (!passed) {
                    localErrors.push(
                      `Dead/no-op expression "${spec.label}" vs neutral (meanAbsDiff=${diff.meanAbsDiff}, changedPixels=${diff.changedPixels})`
                    );
                  }
                }
                expressionDeltas[spec.label] = deltaEntry;
              }

              const runOverrideCheck = (comboLabel, baseLabel, blockedLabel, baseExprName, blockedExprName, overrideProp, isGazeBlocked = false) => {
                const baseBuf = capturedBuffers.get(baseLabel);
                const blockedBuf = capturedBuffers.get(blockedLabel);
                const comboBuf = capturedBuffers.get(comboLabel);
                const baseExpr = em?.getExpression(baseExprName);
                const overrideVal = baseExpr ? baseExpr[overrideProp] : null;
                const blockedDefined = isGazeBlocked
                  ? Boolean((vrm.lookAt && lookAtType !== 'expression') || hasExpr(blockedExprName))
                  : hasExpr(blockedExprName);
                if (!baseBuf || !blockedBuf || !comboBuf || !baseExpr || !blockedDefined) {
                  overrideChecks[comboLabel] = {
                    expression: baseExprName,
                    blockedExpression: blockedExprName,
                    overrideProperty: overrideProp,
                    overrideValue: overrideVal,
                    passed: false,
                    detail: 'Missing base or blocked expression',
                  };
                  localErrors.push(`Override check "${comboLabel}" failed: missing expression(s)`);
                  return;
                }
                const soloBaseDiff = diffPixelBuffers(neutralBuf, baseBuf);
                const soloBlockedDiff = diffPixelBuffers(neutralBuf, blockedBuf);
                const comboFromBase = diffPixelBuffers(baseBuf, comboBuf);
                const flagOk = overrideVal === 'block';
                const blockedVisible = soloBlockedDiff.changedPixels > 0 || soloBlockedDiff.meanAbsDiff >= 0.005;
                const maxAllowedComboDiff = Math.max(0.05, soloBlockedDiff.meanAbsDiff * 0.15);
                const pixelsOk = blockedVisible && comboFromBase.meanAbsDiff <= maxAllowedComboDiff && comboFromBase.changedPixels <= Math.max(12, soloBlockedDiff.changedPixels * 0.15);
                const passed = flagOk && pixelsOk;
                overrideChecks[comboLabel] = {
                  expression: baseExprName,
                  blockedExpression: blockedExprName,
                  overrideProperty: overrideProp,
                  overrideValue: overrideVal,
                  soloBaseDiff: soloBaseDiff.meanAbsDiff,
                  soloBlockedDiff: soloBlockedDiff.meanAbsDiff,
                  comboDiffFromBase: comboFromBase.meanAbsDiff,
                  comboChangedPixelsFromBase: comboFromBase.changedPixels,
                  passed,
                };
                if (!passed) {
                  localErrors.push(
                    `Override check "${comboLabel}" FAILED (${overrideProp}="${overrideVal}", blockedVisible=${blockedVisible}, comboDiffFromBase=${comboFromBase.meanAbsDiff}, changedPx=${comboFromBase.changedPixels})`
                  );
                }
              };

              runOverrideCheck('happy+blink', 'happy@1.0', 'blink@1.0', 'happy', 'blink', 'overrideBlink');
              runOverrideCheck('happy+lookLeft', 'happy@1.0', 'lookLeft', 'happy', 'lookLeft', 'overrideLookAt', true);
              runOverrideCheck('surprised+aa', 'surprised', 'aa', 'surprised', 'aa', 'overrideMouth');
            }
            resetPose();
          } else if (mode === 'motion') {
            setLightingPreset('front');
            resetPose();
            let mixer = null;
            let clip = null;
            let motionValid = true;
            if (hasVrma) {
              const vrmaGltf = await loader.loadAsync('/clip.vrma');
              const vrmAnim = vrmaGltf.userData.vrmAnimations?.[0];
              if (!vrmAnim) {
                localErrors.push('--vrma failed: VRMA file contains 0 vrmAnimations clips');
                motionValid = false;
              } else {
                clip = createVRMAnimationClip(vrmAnim, vrm);
                if (!clip || clip.tracks.length === 0) {
                  localErrors.push('--vrma failed: generated AnimationClip has 0 animation tracks');
                  motionValid = false;
                } else {
                  mixer = new THREE.AnimationMixer(vrm.scene);
                  mixer.clipAction(clip).play();
                }
              }
            }

            if (motionValid) {
              const hipsNode = vrm.humanoid?.getNormalizedBoneNode('hips');
              rootObj.updateMatrixWorld(true);
              const restHipsWorld = hipsNode ? hipsNode.getWorldPosition(new THREE.Vector3()) : null;
              const ls = Math.max(maxDim / 1.65, 0.5);
              const dur = mixer ? Math.max(clip.duration, 0.05) : 2.0;
              const fracs = mixer ? [0.0, 0.2, 0.4, 0.6, 0.8, 0.98] : [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
              const frames = fracs.map(f => f * dur);
              let prevTime = 0;

              const applyProceduralAt = tSec => {
                const phase = tSec * Math.PI;
                const s = Math.sin(phase);
                rotBone('leftUpperLeg', -25 * s, 0, 0);
                rotBone('rightUpperLeg', 25 * s, 0, 0);
                rotBone('leftLowerLeg', 28 * Math.max(0, -s), 0, 0);
                rotBone('rightLowerLeg', 28 * Math.max(0, s), 0, 0);
                rotBone('leftUpperArm', 0, 18 * s, -68);
                rotBone('rightUpperArm', 0, 18 * s, 68);
                rotBone('leftLowerArm', 0, -14, 0);
                rotBone('rightLowerArm', 0, 14, 0);
                rotBone('head', 6 * s, 18 * Math.cos(phase), 0);
              };

              const motionTiles = frames.map((tSec, i) => ({
                yaw: i % 2 === 0 ? 22 : -22,
                pitch: 4,
                skipUpdate: true,
                setup: tile => {
                  const deltaTotal = Math.max(0, tSec - prevTime);
                  const steps = deltaTotal > 0 ? Math.max(1, Math.ceil(deltaTotal / (1 / 60))) : 1;
                  const stepDt = deltaTotal > 0 ? deltaTotal / steps : 0.016;
                  for (let s = 0; s < steps; s++) {
                    const sampleT = prevTime + (deltaTotal > 0 ? (s + 1) * stepDt : 0);
                    if (mixer) {
                      mixer.update(deltaTotal > 0 ? stepDt : 0);
                    } else {
                      applyProceduralAt(sampleT);
                    }
                    vrm.update(stepDt);
                  }
                  prevTime = tSec;
                  rootObj.updateMatrixWorld(true);
                  let dx = 0, dy = 0, dz = 0;
                  if (hipsNode && restHipsWorld) {
                    const curHips = hipsNode.getWorldPosition(new THREE.Vector3());
                    dx = curHips.x - restHipsWorld.x;
                    dy = curHips.y - restHipsWorld.y;
                    dz = curHips.z - restHipsWorld.z;
                    tile.target = [center.x + dx, center.y + dy, center.z + dz];
                  } else {
                    const dynBox = new THREE.Box3().setFromObject(rootObj);
                    if (!dynBox.isEmpty() && Number.isFinite(dynBox.min.x) && Number.isFinite(dynBox.min.y) && Number.isFinite(dynBox.min.z) && Number.isFinite(dynBox.max.x) && Number.isFinite(dynBox.max.y) && Number.isFinite(dynBox.max.z)) {
                      const dc = dynBox.getCenter(new THREE.Vector3());
                      dx = dc.x - center.x;
                      dy = dc.y - center.y;
                      dz = dc.z - center.z;
                      tile.target = [dc.x, dc.y, dc.z];
                    }
                  }
                  keyLight.target.position.set(center.x + dx, center.y + dy, center.z + dz);
                  keyLight.position.set(center.x + dx + 0.8 * ls, center.y + dy + 1.6 * ls, center.z + dz + 2.8 * ls);
                },
              }));
              motionTiles.cols = 3;
              try {
                outputs['stage7_motion_sheet.png'] = renderGrid(motionTiles, 640, 820, 'stage7_motion_sheet.png');
              } finally {
                if (mixer) {
                  mixer.stopAllAction();
                  mixer.uncacheRoot(vrm.scene);
                }
                resetPose();
                setLightingPreset('front');
              }
            }
          }
        }
        } finally {
          // Clean up long-lived helper GPU resources even on thrown errors
          envRT.dispose();
          wireMat.dispose();
          clayMat.dispose();
          fallbackWireMat.dispose();
          mixedOutlineInvisible.dispose();
          for (const q of quadWires) q.wire.geometry.dispose();
        }

        return {
          modes: modesToRun,
          renderDevice,
          files: outputs,
          headCalibration,
          bounds: {
            height: Number(size.y.toFixed(4)),
            width: Number(size.x.toFixed(4)),
            depth: Number(size.z.toFixed(4)),
            minY: Number(box.min.y.toFixed(4)),
            maxY: Number(box.max.y.toFixed(4)),
          },
          hasVrm: Boolean(vrm),
          vrmVersion: vrm?.meta?.metaVersion ?? null,
          hairSegmentsDetected,
          tangentAudit,
          missingBones,
          missingExpressions,
          expressionDeltas,
          overrideChecks,
          warnings: localWarnings,
          errors: localErrors,
          contextLost,
        };
      },
      {
        requestedModes: opts.modes,
        software: opts.software,
        usedAll: opts.usedAll,
        explicitVrmModes: opts.explicitVrmModes,
        hasVrma: Boolean(vrmaBytes),
        headOnlyPortrait: opts.headOnlyPortrait,
        headFrameMode: opts.headFrameMode,
        hairSegmentList: opts.hairSegmentList,
      }
      ),
      new Promise((_, reject) => {
        evalTimer = setTimeout(
          () => reject(new Error(`Browser evaluation timed out after ${opts.evalTimeoutMs}ms`)),
          opts.evalTimeoutMs
        );
      }),
    ]).finally(() => clearTimeout(evalTimer));

    qaReport.modes = result.modes;
    if (opts.software) qaReport.softwareRenderer = result.renderDevice || 'unidentified';
    qaReport.hasVrm = result.hasVrm;
    qaReport.vrmVersion = result.vrmVersion;
    if (result.hairSegmentsDetected) qaReport.hairSegmentsDetected = result.hairSegmentsDetected;
    qaReport.bounds = result.bounds;
    qaReport.tangentAudit = result.tangentAudit;
    qaReport.missingBones = result.missingBones;
    qaReport.missingExpressions = result.missingExpressions;
    qaReport.expressionDeltas = result.expressionDeltas;
    qaReport.overrideChecks = result.overrideChecks;
    qaReport.warnings.push(...result.warnings);
    qaReport.errors.push(...result.errors);
    if (result.contextLost && !qaReport.errors.some(e => e.includes('WebGL context lost'))) {
      qaReport.errors.push('WebGL context lost during rendering');
    }

    const files = Object.entries(result.files).filter(([, b64]) => Boolean(b64));
    const fileEntries = files.filter(([name]) => !name.startsWith('normals/'));
    const dirs = new Set(fileEntries.map(([fname]) => path.dirname(path.join(opts.out, fname))));
    await Promise.all([...dirs].map(d => fs.mkdir(d, { recursive: true })));
    await Promise.all(fileEntries.map(async ([fname, b64]) => {
      const outPath = path.join(opts.out, fname);
      const bytes = Buffer.from(b64, 'base64');
      await fs.writeFile(outPath, bytes);
      const view = fname.replace(/^masks\//, '').replace(/\.png$/, '');
      if (result.headCalibration[view]) {
        qaReport.headCalibration ??= {};
        const entry = qaReport.headCalibration[view] ??= result.headCalibration[view];
        const key = fname.startsWith('masks/') ? 'maskSha256' : 'sha256';
        entry[key] = createHash('sha256').update(bytes).digest('hex');
      }
      console.log(`Saved ${displayPath(outPath)}`);
    }));
    qaReport.files.push(...fileEntries.map(([fname]) => fname));

    const normals = files.filter(([name]) => name.startsWith('normals/'));
    if (normals.length) {
      qaReport.clayNormals = { modelSha256: createHash('sha256').update(modelBytes).digest('hex'), views: {} };
      try {
        await fs.mkdir(path.join(opts.out, 'normals'), { recursive: true });
        for (const [name, b64] of normals) {
          const bytes = Buffer.from(b64, 'base64');
          await fs.writeFile(path.join(opts.out, name), bytes);
          qaReport.clayNormals.views[path.basename(name, '.png')] = createHash('sha256').update(bytes).digest('hex');
          qaReport.files.push(name);
        }
      } catch (err) {
        qaReport.warnings.push('Could not save clay normals: ' + diagnostic(err));
      }
    }

    for (const w of qaReport.warnings) console.warn(`[warn] ${w}`);
    console.log(
      `Summary: modes=${qaReport.modes.join(',')}, hasVrm=${qaReport.hasVrm}, vrmVersion=${qaReport.vrmVersion}, ` +
      `tangentFixes=${qaReport.tangentAudit.patched}, bounds=${JSON.stringify(qaReport.bounds)}`
    );

    if (renderingErrors.length > 0) {
      for (const e of renderingErrors) qaReport.errors.push(`Browser error: ${e}`);
      console.error(`Browser rendering errors (${renderingErrors.length}):`, renderingErrors);
    }
  } catch (err) {
    qaReport.errors.push(diagnostic(err));
    console.error(diagnostic(err));
  } finally {
    if (browser) {
      await browser.close().catch(() => {});
    }
    qaReport.ok = qaReport.errors.length === 0;
    await fs.writeFile(reportPath, JSON.stringify(qaReport, null, 2));
    console.log(`Saved QA report: ${displayPath(reportPath)} (ok=${qaReport.ok})`);
    if (!qaReport.ok) {
      process.exitCode = 1;
    }
  }
}

const isEntrypoint = (() => {
  if (!process.argv[1]) return false;
  try {
    return fsSync.realpathSync(path.resolve(process.argv[1])) === fsSync.realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
})();

if (isEntrypoint) {
  main().catch(error => {
    console.error(diagnostic(error));
    process.exitCode = 1;
  });
}
