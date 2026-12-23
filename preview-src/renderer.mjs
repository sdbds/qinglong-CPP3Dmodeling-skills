import { t } from './i18n.mjs';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { MToonMaterial, MToonMaterialLoaderPlugin, VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { VRMAnimationLoaderPlugin, createVRMAnimationClip } from '@pixiv/three-vrm-animation';
import { bindMToonTangents } from '../skills/qinglong-cpp3dmodeling-skills/scripts/mtoon_tangents.mjs';
import { resolveMeshHairSegment, normTokens, isGenericMeshName } from './vendor/hair.mjs';
import { expressionAt, poseAt, resetPose, sequence } from './poses.mjs';

const ALL_HAIR = ['base', 'front', 'side', 'back', 'top'];
const vec = (...xyz) => new THREE.Vector3(...xyz);
const rad = THREE.MathUtils.degToRad;
const list = v => Array.isArray(v) ? v : [v];
const DEFAULT_LIGHT = -28;
const OBLIQUE_ANGLES = [[40, 35], [-40, 35], [0, 35], [45, 45]];
const FACE_MESH_RE = /^(?:head|face|base_head|face_skin|head_skin)(?:_\d+)?$/;
const FACE_MAT_RE = /^(?:(?:mat|material|mtl)_)?(?:head|face|base_head|face_skin|head_skin|face_eyes)(?:_(?:mat|material|mtl))?(?:_(?:pbr|mtoon))?(?:_\d+)?$/;
const FACE_SUBMAT_RE = /^(?:(?:mat|material|mtl)_)?(?:head|face|base_head|face_skin|head_skin|face_eyes|eyes?|eye_?(?:l|r|balls?|lids?|lash(?:es)?|brows?|liners?|shadows?)|iris(?:es)?|pupils?|sclera|corneas?|brows?|lash(?:es)?|brows?_lash(?:es)?|mouth|mouth_?inner|teeth|tongue|lips?|ears?(?:_[lr])?)(?:_(?:mat|material|mtl))?(?:_(?:pbr|mtoon))?(?:_\d+)?$/;
const abort = () => new DOMException('Superseded by another model', 'AbortError');

export function sanitizePngFilename(raw, fallback = 'avatar') {
  let stem = String(raw ?? '')
    .trim()
    .replace(/\.png$/i, '')
    .replace(/\.(?:vrm|glb|gltf)$/i, '')
    .replace(/[<>:"/\\|?*\x00-\x1f\x7f]+/g, '_')
    .replace(/^\s+|[.\s]+$/g, '');
  if (!stem) stem = fallback;
  if (/^(?:con|prn|aux|nul|com[1-9\xb9\xb2\xb3]|lpt[1-9\xb9\xb2\xb3])(?:$|\.)/i.test(stem)) {
    stem = `_${stem}`;
  }
  return `${stem}.png`;
}

export function triggerPngDownload(dataUrl, filename) {
  if (!dataUrl || !filename || typeof document === 'undefined') return false;
  const b64 = typeof dataUrl === 'string' && dataUrl.startsWith('data:image/png;base64,')
    ? dataUrl.slice('data:image/png;base64,'.length)
    : (typeof dataUrl === 'string' ? (dataUrl.split(',')[1] || '') : '');
  if (!b64 || b64.length === 0) return false;
  let bytes;
  if (typeof Uint8Array.fromBase64 === 'function') {
    bytes = Uint8Array.fromBase64(b64);
  } else {
    const bin = atob(b64);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  }
  if (!bytes.byteLength) return false;
  const safeName = sanitizePngFilename(filename);
  const url = URL.createObjectURL(new Blob([bytes], { type: 'image/png' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = safeName;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  return true;
}

// GLTFLoader already decoded the PBR maps. Keep them outside the MToon shader
// parameters so both modes can share the exact texture coordinates and transforms.
class PreviewToon extends MToonMaterial {
  constructor({ roughnessMap, metalnessMap, aoMap, aoMapIntensity, ...params } = {}) {
    super(params);
    this.pbrMaps = { roughnessMap, metalnessMap, aoMap, aoMapIntensity };
  }
  copy(source) {
    super.copy(source);
    this.pbrMaps = source.pbrMaps;
    return this;
  }
}

async function parseAsset(url, signal, isClip = false) {
  const where = new URL(url, location.href);
  if (where.origin !== location.origin) throw new Error(t('仅允许读取本机项目资源'));
  const response = await fetch(where, { signal, cache: 'no-store', redirect: 'error' });
  if (!response.ok) throw new Error(t('无法读取资源 (') + response.status + ')');
  const bytes = await response.arrayBuffer();
  const view = new DataView(bytes);
  if (bytes.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67 ||
      view.getUint32(4, true) !== 2 || view.getUint32(8, true) !== bytes.byteLength ||
      view.getUint32(16, true) !== 0x4e4f534a) throw new Error(t('文件不完整或不是 GLB 2.0'));
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, view.getUint32(12, true))));
  for (const source of [...(gltf.buffers || []), ...(gltf.images || [])]) {
    if (source.uri != null && !/^data:/i.test(source.uri)) throw new Error(t('预览只允许模型内嵌的资源'));
  }
  const manager = new THREE.LoadingManager();
  manager.setURLModifier(path => {
    if (/^(?:blob:|data:)/i.test(path)) return path;
    throw new Error(t('模型引用了外部资源'));
  });
  const loader = new GLTFLoader(manager);
  loader.register(parser => isClip ? new VRMAnimationLoaderPlugin(parser) : new VRMLoaderPlugin(parser, {
    mtoonMaterialPlugin: new MToonMaterialLoaderPlugin(parser, { materialType: PreviewToon }),
  }));
  return loader.parseAsync(bytes, '');
}

function pbrMaterial(mat, def) {
  const desc = def?.pbrMetallicRoughness || {};
  const textures = mat.pbrMaps;
  return new THREE.MeshStandardMaterial({
    name: mat.name + '_PBR', color: mat.color, map: mat.map || null,
    normalMap: mat.normalMap || null, normalScale: mat.normalScale || new THREE.Vector2(1, 1),
    emissive: mat.emissive || 0, emissiveMap: mat.emissiveMap || null, emissiveIntensity: mat.emissiveIntensity ?? 1,
    roughness: desc.roughnessFactor ?? 1, metalness: desc.metallicFactor ?? (textures.roughnessMap ? 1 : 0),
    roughnessMap: textures.roughnessMap || null, metalnessMap: textures.metalnessMap || null,
    aoMap: textures.aoMap || null, aoMapIntensity: textures.aoMapIntensity ?? 1,
    transparent: mat.transparent, opacity: mat.opacity, alphaTest: mat.alphaTest, side: mat.side,
    depthWrite: mat.depthWrite, vertexColors: mat.vertexColors,
  });
}

function disposeScene(root, extra = []) {
  const resources = new Set(extra), images = new Set();
  root?.removeFromParent();
  root?.traverse(node => {
    if (node.geometry) resources.add(node.geometry);
    if (node.skeleton) resources.add(node.skeleton);
    if (node.material) for (const mat of list(node.material)) resources.add(mat);
  });
  for (const mat of resources) {
    if (!mat?.isMaterial) continue;
    for (const tex of [
      ...Object.values(mat),
      ...Object.values(mat.pbrMaps || {}),
      ...Object.values(mat.uniforms || {}).map(u => u.value),
    ]) {
      if (tex?.isTexture) {
        resources.add(tex);
        if (tex.image?.close) images.add(tex.image);
      }
    }
  }
  for (const res of resources) res?.dispose();
  for (const img of images) img.close();
}

function makeShots(box, face, vrm) {
  const center = box.getCenter(vec()), sz = box.getSize(vec());
  const { x, y, z } = center, h = sz.y;
  const bone = name => vrm?.humanoid.getNormalizedBoneNode(name)?.getWorldPosition(vec());
  const head = bone('head'), hips = bone('hips'), left = bone('leftEye'), right = bone('rightEye');
  const eyes = left && right ? left.lerp(right, .5) : null;
  const foot = bone('leftFoot'), other = bone('rightFoot');
  if (foot && other) foot.lerp(other, .5);
  const centerFace = face.isEmpty() ? null : face.getCenter(vec());
  const faceHeight = centerFace ? face.getSize(vec()).y : h * .2;
  const focus = eyes || centerFace || (head ? head.clone().add(vec(0, h * .06, 0)) : vec(x, y + h * .39, z));
  if (eyes) focus.y -= .035 * faceHeight;
  else focus.z += faceHeight * .28;
  const faceSpan = THREE.MathUtils.clamp(faceHeight * 1.66, .16 * h, h * 1.2);
  const torso = hips && head ? hips.clone().lerp(head, .48) : vec(x, y + h * .118, z);
  const footCenter = foot || vec(x, box.min.y + .07 * h, z + .05 * h);
  const lh = bone('leftHand');
  return {
    body: { center: vec(x, y - h * .012, z), h: h * 1.155, w: Math.max(sz.x, sz.z) * 1.12, yaw: 0, pitch: 1 },
    face: { center: focus, h: faceSpan, w: faceSpan * 1.03, yaw: 0, pitch: 0 },
    oblique: { center: focus, h: faceSpan * 1.08, w: faceSpan * 1.1, yaw: 40, pitch: 35 },
    costume: { center: torso, h: h * .5, w: Math.max(h * .34, sz.x * .48), yaw: 12, pitch: 5 },
    shoes: { center: footCenter, h: h * .25, w: h * .27, yaw: 32, pitch: 21 },
    hand: { center: lh || center, h: h * .19, w: h * .21, yaw: 18, pitch: 12 },
  };
}

function makeModel(data) {
  const { parser } = data, vrm = data.userData.vrm;
  const root = vrm?.scene || data.scene;
  const extra = new Set();
  try {
    if (vrm) VRMUtils.rotateVRM0(vrm);
    bindMToonTangents(root, { computeMissing: true });
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(root);
    const sz = box.getSize(vec());
    if (box.isEmpty() || !Number.isFinite(sz.length()) || sz.y < 1e-6) throw new Error(t('模型没有有效的显示范围'));

    const face = new THREE.Box3(), center = box.getCenter(vec());
    const meshes = [], bones = new Set(), segments = new Set(), materials = new Map();
    const hide = new THREE.MeshBasicMaterial({ visible: false });
    extra.add(hide);
    // Per-model depth materials avoid reusing a previous model's disposed map
    // in Three's shared shadow pass after a hot swap to an untextured asset.
    const depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
    extra.add(depth);
    let triangles = 0;
    root.traverse(node => {
      if (!node.isMesh) return;
      const original = node.material, mats = list(original);
      const outline = node.isOutline || mats.every(m => m.isOutline);
      const segment = resolveMeshHairSegment(node);
      if (node.isSkinnedMesh) {
        node.frustumCulled = false;
        for (const joint of node.skeleton.bones) bones.add(joint);
      }
      if (!outline) {
        const geom = node.geometry;
        triangles += Math.floor((geom.index || geom.attributes.position).count / 3);
        if (segment) segments.add(segment);
        const nonOutlineMats = mats.filter(m => m && !m.isOutline);
        const isFaceNode = !segment && (
          FACE_MESH_RE.test(normTokens(node.name)) ||
          (isGenericMeshName(node.name) &&
            nonOutlineMats.length > 0 &&
            nonOutlineMats.some(m => FACE_MAT_RE.test(normTokens(m.name))) &&
            nonOutlineMats.every(m => FACE_SUBMAT_RE.test(normTokens(m.name))))
        );
        if (isFaceNode) {
          face.expandByObject(node);
        }
      }
      node.castShadow = !outline;
      node.receiveShadow = !outline;
      node.customDepthMaterial = depth;
      for (const mat of mats) {
        extra.add(mat);
        if (mat.isOutline) mat.shadowSide = THREE.BackSide;
        if (mat.isOutline || !mat.isMToonMaterial || materials.has(mat)) continue;
        const assoc = parser.associations.get(node);
        const index = parser.associations.get(mat)?.materials ??
          parser.json.meshes[assoc?.meshes]?.primitives[assoc?.primitives]?.material;
        const def = parser.json.materials?.[index] || parser.json.materials?.find(x => x.name === mat.name);
        const pbr = pbrMaterial(mat, def);
        materials.set(mat, pbr);
        extra.add(pbr);
      }
      meshes.push({ node, original, visible: node.visible, outline, segment });
    });
    if (triangles === 0) throw new Error(t('模型没有有效三角面'));
    const hasSkin = bones.size > 0;
    for (const { node } of Object.values(vrm?.humanoid?.rawHumanBones || {})) bones.add(node);
    const toPbr = mat => mat.isOutline ? hide : materials.get(mat) || mat;
    for (const mesh of meshes) {
      mesh.pbr = Array.isArray(mesh.original) ? mesh.original.map(toPbr) : toPbr(mesh.original);
    }
    const shots = makeShots(box, face, vrm);
    if (!face.isEmpty() && face.getSize(vec()).y > sz.y * .36) {
      shots.shoes = shots.costume = shots.body;
    }
    const meta = {
      height: sz.y, triangles, hasSkin, bones: bones.size, hasVrm: !!vrm, hasMToon: materials.size > 0,
      hair: ALL_HAIR.filter(id => segments.has(id)),
      expressions: Object.keys(vrm?.expressionManager?.expressionMap || {}),
    };
    const overlays = new THREE.Group();
    const model = {
      root, vrm, meshes, bones, shots, center, size: sz, box, meta, overlays,
      dispose() {
        model.mixer?.stopAllAction();
        model.mixer?.uncacheRoot(root);
        // Wire overlays only borrow the geometry and material.
        for (const entry of meshes) entry.lines?.removeFromParent();
        disposeScene(overlays);
        disposeScene(root, extra);
      },
    };
    return model;
  } catch (e) {
    disposeScene(root, extra);
    throw e;
  }
}

// Raw skin joints only: the VRM normalized control rig would duplicate the overlay.
function makeRig(model) {
  const joints = [...model.bones];
  const group = new THREE.Group();
  model.overlays.add(group);
  const lines = joints.filter(b => model.bones.has(b.parent)).flatMap(b => [b.parent, b]);
  const build = (type, material, nodes, order) => {
    const geom = new THREE.BufferGeometry();
    const pos = new THREE.BufferAttribute(new Float32Array(nodes.length * 3), 3);
    geom.setAttribute('position', pos);
    const obj = new type(geom, material);
    obj.renderOrder = order;
    obj.frustumCulled = false;
    group.add(obj);
    return () => {
      const p = vec();
      nodes.forEach((joint, i) => {
        p.setFromMatrixPosition(joint.matrixWorld);
        pos.setXYZ(i, p.x, p.y, p.z);
      });
      pos.needsUpdate = true;
    };
  };
  const flags = { transparent: true, depthWrite: false, depthTest: false };
  const draw = [
    build(THREE.LineSegments, new THREE.LineBasicMaterial({ ...flags, color: 0x24edff }), lines, 900),
    build(THREE.Points, new THREE.PointsMaterial({ ...flags, color: 0x074958, size: 7, sizeAttenuation: false }), joints, 901),
    build(THREE.Points, new THREE.PointsMaterial({ ...flags, color: 0xe7fffa, size: 4, sizeAttenuation: false }), joints, 902),
  ];
  group.updateRig = () => draw.forEach(fn => fn());
  return group;
}

function makeRuler(model) {
  const { box, size, center } = model;
  const group = new THREE.Group();
  const points = [], h = size.y, x = box.min.x - h * .02, z = center.z;
  const tick = 10 ** Math.floor(Math.log10(h)) / 10;
  const flags = { transparent: true, depthTest: false, depthWrite: false };
  points.push(vec(x, box.min.y, z), vec(x, box.max.y, z));
  for (let i = 0; i * tick <= h + .00001; i++) {
    const y = box.min.y + i * tick;
    points.push(vec(x, y, z), vec(x + h * (i % 5 === 0 ? .04 : .017), y, z));
  }
  points.push(vec(x, box.max.y, z), vec(x + h * .04, box.max.y, z));
  const ruler = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({ ...flags, color: 0x146d74 }));
  const label = document.createElement('canvas');
  label.width = 256;
  label.height = 64;
  const ctx = label.getContext('2d');
  ctx.fillStyle = '#125058';
  ctx.font = 'bold 40px sans-serif';
  ctx.fillText(h.toFixed(3) + ' m', 10, 46);
  const texture = new THREE.CanvasTexture(label);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ ...flags, map: texture, toneMapped: false }));
  sprite.scale.set(.19 * h, .0475 * h, 1);
  sprite.position.set(x + .14 * h, box.max.y, z);
  group.add(ruler, sprite);
  model.overlays.add(group);
  return group;
}

export async function createViewer(canvas, { onChange, onError, onRender, onUserOrbit } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, preserveDrawingBuffer: true });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.02;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  const baseFov = 32;
  const halfSpan = Math.tan(rad(baseFov / 2));
  const camera = new THREE.PerspectiveCamera(baseFov, 1, .005, 25);
  camera.position.z = 3;
  const reducedMotionQuery = typeof window !== 'undefined' ? window.matchMedia?.('(prefers-reduced-motion: reduce)') : null;
  let reducedMotion = !!reducedMotionQuery?.matches;
  const orbit = new OrbitControls(camera, canvas);
  orbit.enableDamping = !reducedMotion;
  orbit.dampingFactor = 0.085;
  orbit.minPolarAngle = .09;
  orbit.maxPolarAngle = Math.PI * .84;
  orbit.autoRotateSpeed = 1.65;
  orbit.zoomToCursor = true;
  const key = new THREE.DirectionalLight(0xffffff, 2.24);
  const fill = new THREE.HemisphereLight(0xf6f8ff, 0xe8dee0, .72);
  const rim = new THREE.DirectionalLight(0xfff1e0, .28);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.bias = -.00018;
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(8, 8),
    new THREE.ShadowMaterial({ color: 0x192843, opacity: .105, depthWrite: false }),
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground, key, key.target, fill, rim, rim.target);
  scene.environmentIntensity = .22;

  let environment, model, pending, clipPending, disposed = false, contextLost = false;
  let request = 0, lastTick = 0, settleUntil = 0, internal = false, stepping = false;
  let shader = 'toon', shot = 'body', obliqueIdx = 0, manualOrbit = false, light = DEFAULT_LIGHT, spin = false, wire = false, skeleton = false;
  let hair = ALL_HAIR, demoState = null, demoHair = null, demoLight = null, demoWire = false;
  const wireMat = new THREE.MeshBasicMaterial({ color: 0x064956, wireframe: true, transparent: true, depthWrite: false, opacity: .58 });
  const prevPos = vec(), prevTarget = vec();
  const drawing = () => !disposed && !contextLost && model;

  function onMotionChange(event) {
    reducedMotion = !!event.matches;
    orbit.enableDamping = !reducedMotion;
    if (reducedMotion) {
      orbit.autoRotate = false;
      internal = true;
      try {
        orbit.update();
      } finally {
        internal = false;
      }
    }
    refresh();
  }
  reducedMotionQuery?.addEventListener?.('change', onMotionChange);

  function setupEnvironment() {
    if (environment) return;
    const pmrem = new THREE.PMREMGenerator(renderer), room = new RoomEnvironment();
    try {
      environment = pmrem.fromScene(room, .04);
      scene.environment = environment.texture;
    } finally {
      room.dispose();
      pmrem.dispose();
    }
  }

  function paint() {
    request = 0;
    if (!drawing()) return;
    const now = performance.now();
    const dt = THREE.MathUtils.clamp((now - lastTick) / 1000, .001, .033);
    lastTick = now;
    const spinning = spin && !demoState && !reducedMotion;
    let dampingActive = false;
    if (orbit.enableDamping || spinning) {
      prevPos.copy(camera.position);
      prevTarget.copy(orbit.target);
      stepping = true;
      orbit.autoRotate = spinning;
      try {
        orbit.update(dt);
      } finally {
        orbit.autoRotate = false;
        stepping = false;
      }
      dampingActive = orbit.enableDamping && (
        prevPos.distanceTo(camera.position) > 1e-5 ||
        prevTarget.distanceTo(orbit.target) > 1e-5
      );
      if (dampingActive || spinning) onChange?.(getCamera());
    }
    const { center, size } = model;
    const scale = Math.max(...size.toArray()) / 1.65;
    const a = orbit.getAzimuthalAngle() + rad(demoLight ?? light);
    key.position.set(3.65 * Math.sin(a), 2.55, 3.65 * Math.cos(a)).multiplyScalar(scale).add(center);
    rim.position.set(-1.8 * Math.sin(a), .8, -2.7 * Math.cos(a)).multiplyScalar(scale).add(center);
    model.vrm?.update(dt);
    if (model.rig?.visible) {
      model.root.updateMatrixWorld();
      model.rig.updateRig();
    }
    renderer.render(scene, camera);
    onRender?.();
    if (spinning || dampingActive || (model.vrm?.springBoneManager && now < settleUntil)) refresh();
  }
  function refresh(settle = 0) {
    if (settle) settleUntil = performance.now() + settle;
    if (drawing() && !request) request = requestAnimationFrame(paint);
  }

  // Keep lens position and target fixed during a resize. Moving the camera to
  // fit a narrow viewport changes the perspective of features at different depths.
  let fitAspect = 1;
  let viewport = { width: 1, height: 1, top: 0, bottom: 0 };
  function project() {
    const { width, height, top, bottom } = viewport;
    const usable = Math.min(height - top - bottom, width / fitAspect);
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(halfSpan * height / usable));
    // Aspect comes from the entire displayed canvas. Insets only shift the
    // optical center, never scale the vertical and horizontal axes differently.
    camera.setViewOffset(width, height, 0, (bottom - top) / 2, width, height);
  }
  function getCamera() {
    return { position: camera.position.toArray(), target: orbit.target.toArray(), shot, fitAspect };
  }
  function setCamera(state) {
    if (!state) return;
    internal = true;
    const prevDamping = orbit.enableDamping;
    try {
      if (state.shot && state.shot !== 'oblique') obliqueIdx = 0;
      shot = state.shot || shot;
      if (state.fitAspect > 0 && state.fitAspect !== fitAspect) {
        fitAspect = state.fitAspect;
        project();
      }
      orbit.enableDamping = false;
      orbit.update();
      camera.position.fromArray(state.position);
      orbit.target.fromArray(state.target);
      orbit.update();
    } finally {
      orbit.enableDamping = prevDamping;
      internal = false;
    }
    refresh();
  }
  function shotView(name, { yaw, pitch, scale = 1, lift = 0 } = {}) {
    const s = model.shots[name] || model.shots.body;
    const [obYaw, obPitch] = name === 'oblique' ? OBLIQUE_ANGLES[obliqueIdx] : [s.yaw, s.pitch];
    const target = s.center.clone();
    target.y += lift * model.size.y;
    const distance = s.h * scale / (2 * halfSpan);
    const pos = vec().setFromSphericalCoords(distance, rad(90 - (pitch ?? obPitch)), rad(yaw ?? obYaw)).add(target);
    return { position: pos.toArray(), target: target.toArray(), shot: name, fitAspect: s.w / s.h };
  }
  function frame(name) {
    obliqueIdx = name === 'oblique' && shot === 'oblique' && !manualOrbit
      ? (obliqueIdx + 1) % OBLIQUE_ANGLES.length
      : 0;
    manualOrbit = false;
    shot = name;
    if (model) {
      setCamera(shotView(name));
      onChange?.(getCamera());
    }
  }
  orbit.addEventListener('start', () => {
    manualOrbit = true;
    onUserOrbit?.();
  });
  orbit.addEventListener('change', () => {
    if (stepping) return;
    if (!internal) onChange?.(getCamera());
    refresh();
  });

  function resize() {
    if (disposed) return;
    const { width, height } = canvas.getBoundingClientRect();
    if (width < 1 || height < 1) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    const [top = 0, bottom = 0] = (canvas.dataset.insets || '').split(',').map(v => Math.max(0, Number(v) || 0));
    const factor = Math.min(1, height * .85 / Math.max(1, top + bottom));
    viewport = { width, height, top: top * factor, bottom: bottom * factor };
    if (renderer.getPixelRatio() !== dpr ||
        canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
      renderer.setDrawingBufferSize(width, height, dpr);
      // A split panel may be a fractional CSS pixel wide.
      renderer.setViewport(0, 0, canvas.width / dpr, canvas.height / dpr);
    }
    project();
    refresh();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  window.addEventListener('resize', resize);
  resize();

  function configure() {
    const { size, center, box } = model;
    const extent = Math.max(...size.toArray()), radius = extent * .7;
    camera.near = extent * .002;
    camera.far = extent * 24;
    camera.updateProjectionMatrix();
    orbit.minDistance = extent * .044;
    orbit.maxDistance = extent * 10;
    ground.position.set(center.x, box.min.y - .0002 * extent, center.z);
    ground.scale.setScalar(extent);
    key.target.position.copy(center);
    rim.target.position.copy(center);
    key.shadow.normalBias = extent * .001;
    Object.assign(key.shadow.camera, {
      left: -radius, right: radius, top: radius, bottom: -radius,
      near: extent * .1, far: extent * 8,
    });
    key.shadow.camera.updateProjectionMatrix();
  }
  function display() {
    if (!model) return;
    const toon = shader === 'toon' && model.meta.hasMToon;
    const active = demoHair || hair;
    key.intensity = toon ? 2.24 : 2.1;
    fill.intensity = toon ? .72 : 1;
    rim.intensity = toon ? .28 : .8;
    for (const entry of model.meshes) {
      const { node, segment, outline } = entry;
      node.visible = entry.visible && (toon || !outline) && (!segment || active.includes(segment));
      node.material = toon ? entry.original : entry.pbr;
      if (!outline && (wire || demoWire) && !entry.lines) {
        // Use the same skinned geometry, morphs and skeleton without another GLB decode.
        const lines = node.isSkinnedMesh ? new THREE.SkinnedMesh(node.geometry, wireMat) : new THREE.Mesh(node.geometry, wireMat);
        if (node.isSkinnedMesh) lines.bind(node.skeleton, node.bindMatrix);
        lines.morphTargetInfluences = node.morphTargetInfluences;
        lines.frustumCulled = false;
        lines.renderOrder = 100;
        node.add(lines);
        entry.lines = lines;
      }
      if (entry.lines) entry.lines.visible = wire || demoWire;
    }
    const showRig = skeleton || demoState?.name === 'skeleton' || demoState?.name === 'proportions';
    if (showRig && model.meta.bones && !model.rig) model.rig = makeRig(model);
    if (model.rig) model.rig.visible = showRig;
    const showRuler = demoState?.name === 'proportions';
    if (showRuler && !model.ruler) model.ruler = makeRuler(model);
    if (model.ruler) model.ruler.visible = showRuler;
    refresh();
  }

  function stopDemo() {
    if (!demoState || !model) return;
    const previous = demoState.camera;
    if (model.mixer) model.mixer.stopAllAction();
    resetPose(model.vrm);
    model.vrm?.humanoid?.update();
    model.root.updateMatrixWorld(true);
    model.vrm?.springBoneManager?.reset();
    demoState = null;
    demoHair = demoLight = null;
    demoWire = false;
    wireMat.opacity = .58;
    setCamera(previous);
    display();
    refresh(600);
  }
  function demo(name, time = 0, options = {}) {
    if (!name) { stopDemo(); return true; }
    if (!model) return false;
    const { vrm, meta } = model;
    if (demoState && demoState.name !== name) stopDemo();
    if ((name === 'rig' || name === 'motion') && (!vrm?.humanoid || !meta.hasSkin)) return false;
    if (name === 'clip' && (!model.mixer || !meta.hasSkin)) return false;
    if (name === 'skeleton' && !meta.bones || name === 'hair' && !meta.hair.length) return false;
    if (name === 'expressions') {
      if (!vrm?.expressionManager) return false;
      const channels = options.expression?.split('+').map(s => s.replace(/\([^)]*\)$/, '').split('@')[0]);
      if (channels?.some(s => !(vrm.lookAt && /^look(Up|Down|Left|Right)$/.test(s)) && !meta.expressions.includes(s))) return false;
      if (!channels && !meta.expressions.length) return false;
    }
    const t = THREE.MathUtils.clamp(time, 0, 1);
    const first = demoState?.name !== name;
    if (first) {
      demoState = { name, camera: getCamera(), time: 0 };
      if (name === 'clip') model.mixer.clipAction(model.clip).play();
    }
    if (vrm && (t < demoState.time || t - demoState.time > .15)) vrm.springBoneManager?.reset();
    demoState.time = t;
    let preset = 'body', angle = {}, cameraMotion = false;
    const wave = Math.sin(t * 2 * Math.PI);
    if (name === 'rig' || name === 'motion') {
      resetPose(vrm);
      const pose = poseAt(vrm, t, name === 'motion' ? 'walk' : options.pose, meta.height);
      if (pose === 'head') preset = 'face';
      if (pose === 'fist') preset = 'hand';
      if (pose === 'sit') angle.yaw = 45;
      else if (pose === 'arms' || pose === 'elbows') angle = { scale: 1.24, lift: .1, yaw: 20 };
      else if (pose === 'walk') angle.yaw = 28;
      if (demoState.pose !== pose) cameraMotion = true;
      demoState.pose = pose;
    } else if (name === 'expressions') {
      resetPose(vrm);
      expressionAt(vrm, t, options.expression, meta.expressions);
      preset = 'face';
      const parsedYaw = Number(options.expression?.match(/\(([+-]?\d+(?:\.\d+)?)\)$/)?.[1]);
      angle.yaw = options.yaw ?? (Number.isFinite(parsedYaw) ? parsedYaw : 0);
      const nextShot = options.shot || preset;
      if (demoState.yaw !== angle.yaw || demoState.shot !== nextShot) cameraMotion = true;
      demoState.yaw = angle.yaw;
      demoState.shot = nextShot;
    } else if (name === 'clip') {
      model.mixer.setTime(t * model.clip.duration * .99999);
      const hip = vrm.humanoid.getNormalizedBoneNode('hips');
      if (hip) {
        const point = hip.getWorldPosition(vec());
        const offset = point.clone().sub(demoState.hip || point);
        camera.position.add(offset);
        orbit.target.add(offset);
        demoState.hip = point;
      }
    } else if (name === 'wire') {
      demoWire = true;
      wireMat.opacity = .25 + .39 * Math.min(1, 5 * t, 5 * (1 - t));
    } else if (name === 'light') {
      demoLight = -180 + 360 * t;
    } else if (name === 'hair') {
      const [part] = sequence([...meta.hair, 'all'], t);
      demoHair = part === 'all' ? ALL_HAIR : [part];
      preset = 'face';
      angle = { scale: 1.26, yaw: 22 * wave };
      cameraMotion = true;
    } else if (name === 'turn') {
      angle.yaw = 360 * t;
      cameraMotion = true;
    } else if (name === 'face' || name === 'focus') {
      preset = name === 'face' ? 'face' : 'body';
      angle.yaw = 16 * wave;
      cameraMotion = true;
    } else if (name === 'skeleton' || name === 'proportions') {
      angle.scale = 1.09;
      angle.yaw = name === 'skeleton' ? 26 * wave : 6 * wave;
      cameraMotion = true;
    }
    if (first || cameraMotion) {
      const dst = shotView(options.shot || preset, angle);
      if (name === 'focus' || name === 'face') {
        const blend = THREE.MathUtils.smoothstep(t, 0, .3);
        dst.fitAspect = THREE.MathUtils.lerp(demoState.camera.fitAspect, dst.fitAspect, blend);
        for (const key of ['position', 'target']) {
          dst[key] = dst[key].map((v, i) => THREE.MathUtils.lerp(demoState.camera[key][i], v, blend));
        }
      }
      setCamera(dst);
    }
    if (first || name === 'hair') display();
    refresh();
    return true;
  }
  function reset() {
    stopDemo();
    light = DEFAULT_LIGHT;
    hair = ALL_HAIR;
    spin = wire = skeleton = false;
    obliqueIdx = 0;
    manualOrbit = false;
    frame('body');
    display();
  }
  function withTransparentFrame(captureFn) {
    const gl = renderer.getContext?.();
    if (!drawing() || !gl || gl.isContextLost() || !(canvas.width > 0 && canvas.height > 0)) return null;
    const prevGround = ground.visible;
    const prevOverlays = model.overlays.visible;
    const prevClearColor = renderer.getClearColor(new THREE.Color());
    const prevClearAlpha = renderer.getClearAlpha();
    const keepOverlays = skeleton || demoState?.name === 'skeleton' || demoState?.name === 'proportions';
    try {
      ground.visible = false;
      if (!keepOverlays) model.overlays.visible = false;
      renderer.setClearColor(0x000000, 0);
      const { center, size } = model;
      const scale = Math.max(...size.toArray()) / 1.65;
      const a = orbit.getAzimuthalAngle() + rad(demoLight ?? light);
      key.position.set(3.65 * Math.sin(a), 2.55, 3.65 * Math.cos(a)).multiplyScalar(scale).add(center);
      rim.position.set(-1.8 * Math.sin(a), .8, -2.7 * Math.cos(a)).multiplyScalar(scale).add(center);
      if (model.rig?.visible && model.overlays.visible) {
        model.root.updateMatrixWorld();
        model.rig.updateRig();
      }
      renderer.clear(true, true, true);
      renderer.render(scene, camera);
      if (contextLost || gl.isContextLost()) return null;
      return captureFn();
    } finally {
      ground.visible = prevGround;
      model.overlays.visible = prevOverlays;
      renderer.setClearColor(prevClearColor, prevClearAlpha);
      if (!contextLost && !gl.isContextLost()) {
        renderer.render(scene, camera);
        onRender?.();
      }
    }
  }
  function snapshotPng(filename) {
    const dataUrl = withTransparentFrame(() => {
      const raw = canvas.toDataURL('image/png');
      return raw && (raw.split(',')[1] || '').length > 0 ? raw : null;
    });
    if (filename && dataUrl) triggerPngDownload(dataUrl, filename);
    return dataUrl;
  }
  function captureToContext(ctx, sx, sy, sw, sh, dx, dy, dw, dh) {
    if (!ctx || !(sw > 0 && sh > 0 && dw > 0 && dh > 0)) return false;
    return Boolean(withTransparentFrame(() => {
      ctx.drawImage(canvas, sx, sy, sw, sh, dx, dy, dw, dh);
      return true;
    }));
  }

  async function load(url) {
    if (disposed) throw abort();
    pending?.abort();
    const controller = pending = new AbortController();
    const data = await parseAsset(url, controller.signal);
    const candidate = makeModel(data);
    if (controller.signal.aborted) { candidate.dispose(); throw abort(); }
    const previous = model, before = demoState?.camera || getCamera();
    const restore = previous && previous.size.y / candidate.size.y > .5 && previous.size.y / candidate.size.y < 2;
    try {
      if (contextLost) throw new Error(t('WebGL 上下文不可用'));
      setupEnvironment();
      stopDemo();
      if (previous) scene.remove(previous.root, previous.overlays);
      model = candidate;
      configure();
      scene.add(model.root, model.overlays);
      if (restore) {
        setCamera(before);
      } else {
        obliqueIdx = 0;
        manualOrbit = false;
        setCamera(shotView(shot));
      }
      display();
      model.vrm?.update(1 / 60);
      renderer.render(scene, camera);
      onRender?.();
      if (renderer.getContext().isContextLost()) throw new Error(t('WebGL 上下文不可用'));
    } catch (e) {
      candidate.dispose();
      model = previous;
      if (previous) {
        scene.add(previous.root, previous.overlays);
        configure();
        setCamera(before);
        display();
      }
      throw e;
    }
    previous?.dispose();
    refresh(800);
    return model.meta;
  }
  async function loadClip(url) {
    if (!model?.vrm || !model.meta.hasSkin) throw new Error(t('动作演示需要已蒙皮的 VRM 模型'));
    clipPending?.abort();
    const target = model;
    const controller = clipPending = new AbortController();
    const data = await parseAsset(url, controller.signal, true);
    try {
      if (controller.signal.aborted || target !== model) throw abort();
      const anim = data.userData.vrmAnimations?.[0];
      if (!anim) throw new Error(t('动作文件缺少 VRMA 动画'));
      const clip = createVRMAnimationClip(anim, target.vrm);
      if (!clip?.tracks.length || !(clip.duration > 0)) throw new Error(t('动作文件没有有效轨道'));
      stopDemo();
      target.mixer?.uncacheRoot(target.root);
      target.mixer = new THREE.AnimationMixer(target.root);
      target.clip = clip;
      return clip.duration;
    } finally { disposeScene(data.scene); }
  }

  function lost(event) {
    event.preventDefault();
    contextLost = true;
    onError?.(new Error(t('WebGL 上下文丢失，等待恢复')));
  }
  function restored() {
    contextLost = false;
    environment?.dispose();
    environment = null;
    if (model) setupEnvironment();
    refresh();
  }
  canvas.addEventListener('webglcontextlost', lost);
  canvas.addEventListener('webglcontextrestored', restored);
  function dispose() {
    if (disposed) return;
    disposed = true;
    pending?.abort();
    clipPending?.abort();
    cancelAnimationFrame(request);
    observer.disconnect();
    window.removeEventListener('resize', resize);
    reducedMotionQuery?.removeEventListener?.('change', onMotionChange);
    canvas.removeEventListener('webglcontextlost', lost);
    canvas.removeEventListener('webglcontextrestored', restored);
    orbit.dispose();
    model?.dispose();
    model = null;
    wireMat.dispose();
    environment?.dispose();
    key.shadow.dispose();
    disposeScene(ground);
    renderer.dispose();
  }
  return {
    load, loadClip, dispose, reset, frame, demo, setCamera, getCamera, resize, snapshotPng, captureToContext,
    markManualOrbit() { manualOrbit = true; },
    setMode(mode) { shader = mode; display(); },
    setWire(on) { wire = !!on; display(); },
    setSkeleton(on) { skeleton = !!on; display(); },
    setLight(degrees) { light = Number(degrees); refresh(); },
    setSpin(on) { spin = !!on; refresh(); },
    setHair(visible) { hair = [...visible]; display(); },
  };
}
