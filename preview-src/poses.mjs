// Illustrative previews of the skill's rig poses, not evidence of a QA pass.
import { MathUtils } from 'three';

const DEG = Math.PI / 180;
const poses = ['arms', 'elbows', 'sit', 'twist', 'head', 'fist', 'sway'];
const gaze = { lookLeft: [-22, 0], lookRight: [22, 0], lookUp: [0, -14], lookDown: [0, 14] };

export function sequence(items, t) {
  const index = Math.min(items.length - 1, Math.floor(t * items.length));
  return [items[index], t * items.length - index];
}

export function resetPose(vrm) {
  vrm?.humanoid?.resetNormalizedPose();
  vrm?.expressionManager?.resetValues();
  vrm?.lookAt?.reset();
}

export function poseAt(vrm, t, pose, height) {
  const [id, phase] = pose ? [pose, t] : sequence(poses, t);
  const amount = MathUtils.smoothstep(Math.min(phase, 1 - phase), 0, .42);
  const wave = Math.sin(2 * Math.PI * phase);
  const bone = name => vrm.humanoid.getNormalizedBoneNode(name);
  const rot = (name, x, y, z) => bone(name)?.rotation.set(x * DEG, y * DEG, z * DEG);
  for (const side of ['left', 'right']) {
    const sign = side === 'left' ? 1 : -1;
    const arm = side + 'UpperArm', elbow = side + 'LowerArm';
    if (id === 'walk') {
      rot(side + 'UpperLeg', -25 * sign * wave, 0, 0);
      rot(side + 'LowerLeg', 28 * Math.max(0, -sign * wave), 0, 0);
      rot(arm, 0, 18 * wave, -68 * sign);
      rot(elbow, 0, -14 * sign, 0);
    } else if (id === 'arms') {
      rot(arm, -15 * amount, 0, sign * 60 * amount);
    } else if (id === 'elbows') {
      rot(arm, -30 * amount, 0, 35 * sign * amount);
      rot(elbow, 0, -115 * sign * amount, 0);
    } else if (id === 'sit') {
      rot(side + 'UpperLeg', -88 * amount, 0, 0);
      rot(side + 'LowerLeg', 88 * amount, 0, 0);
      rot(arm, 0, -22 * sign * amount, -62 * sign * amount);
      rot(elbow, 0, -45 * sign * amount, 0);
    } else if (id === 'fist') {
      for (const finger of ['Index', 'Middle', 'Ring', 'Little']) {
        rot(side + finger + 'Proximal', 0, 0, -75 * sign * amount);
        rot(side + finger + 'Intermediate', 0, 0, -85 * sign * amount);
        rot(side + finger + 'Distal', 0, 0, -55 * sign * amount);
      }
      rot(side + 'ThumbMetacarpal', 20 * amount, 30 * sign * amount, -25 * sign * amount);
      rot(side + 'ThumbProximal', 10 * amount, 35 * sign * amount, -35 * sign * amount);
      rot(side + 'ThumbDistal', 0, 20 * sign * amount, -45 * sign * amount);
    } else {
      rot(arm, 0, 0, -60 * sign * amount);
    }
  }
  if (id === 'sway') {
    const hips = bone('hips');
    const sway = Math.sin(phase * 4 * Math.PI) * (1 - MathUtils.smoothstep(phase, .58, .8));
    if (hips) hips.position.x += .084 * height * sway;
    rot('hips', 0, 14 * sway, -8 * sway);
    rot('spine', 0, 8 * sway, 5 * sway);
    rot('head', 6 * amount, -18 * sway, 8 * sway);
  } else if (id === 'twist') {
    rot('spine', 0, 15 * wave, 0);
    rot('chest', 0, 15 * wave, 0);
    rot('head', 15 * amount, -35 * wave, 10 * wave);
  } else if (id === 'head') {
    rot('head', 8 * amount, 50 * wave, 0);
  } else if (id === 'walk') {
    rot('head', 6 * wave, 18 * Math.cos(t * 2 * Math.PI), 0);
  }
  return id;
}

export function expressionAt(vrm, t, selection, available) {
  const [names, phase] = selection ? [selection, t] : sequence(available, t);
  if (!names) return;
  const amount = MathUtils.smoothstep(Math.min(phase, 1 - phase), 0, .44);
  for (const entry of names.split('+')) {
    const [name, scale] = entry.replace(/\([^)]*\)$/, '').split('@');
    const value = amount * (scale ? MathUtils.clamp(Number(scale) || 0, 0, 1) : 1);
    if (vrm.lookAt && Object.hasOwn(gaze, name)) {
      const [yaw, pitch] = gaze[name];
      vrm.lookAt.yaw = yaw * value;
      vrm.lookAt.pitch = pitch * value;
    } else if (available.includes(name)) {
      vrm.expressionManager.setValue(name, value);
    }
  }
}
