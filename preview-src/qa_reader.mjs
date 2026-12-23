import { language, t, wordSpace } from './i18n.mjs';
import {
  directions, explainIssue, expressionKeys, expressionName, poses, presets, sheets, viewName
} from './qa_presets.mjs';

const list = value => Array.isArray(value) ? value : [];
const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const pathOf = file => String(file?.path || '').replaceAll('\\', '/');
const ends = (file, name) => ('/' + pathOf(file)).endsWith('/' + name);
const count = value => Number.isFinite(value) ? value : list(value).length;
const number = value => Number(value.toFixed(3)).toLocaleString(language);

function outcome(data) {
  if (!record(data)) return 'missing';
  if (data.skipped === true) return 'skipped';
  switch (String(data.status).toLowerCase()) {
    case 'pass': case 'passed': return 'pass';
    case 'fail': case 'failed': case 'needs_revision': return 'fail';
    case 'warn': case 'warning': return 'warning';
    case 'skip': case 'skipped': return 'skipped';
    case 'error': return 'error';
    case 'awaiting_user_confirmation': case 'manual': return 'manual';
  }
  if (typeof data.ok === 'boolean') return data.ok ? 'pass' : 'fail';
  if (typeof data.passed === 'boolean') return data.passed ? 'pass' : 'fail';
  return 'manual';
}

// Keep evidence and illustrative poses separate, including when a report is absent.
function demo(preset, label, description, options = {}, duration = 3) {
  return { kind: 'demo', preset, label, description, options, duration };
}
function image(file, label, description, view) {
  return { kind: 'image', url: file.url, label, description, view, duration: 2.5 };
}

function expressionDetails(data, key) {
  const measure = data.expressionDeltas?.[key];
  const combo = data.overrideChecks?.[key];
  const details = combo || measure;
  if (!record(details)) return '';
  const pixels = combo ? combo.comboChangedPixelsFromBase : measure.changedPixels;
  const parts = [];
  if (typeof details.passed === 'boolean') parts.push(details.passed ? t('此项通过') : t('此项未通过'));
  if (Number.isFinite(pixels)) parts.push((combo ? t('相对主表情') : t('相对自然表情')) + t('变化 ') + number(pixels) + t(' 像素'));
  return parts.join(t('，'));
}

function frames(type, file, purpose, data = {}) {
  if (!file) return [];
  const [, cols, rawLabels] = sheets[type];
  const labels=rawLabels.map((label,index)=>{
    if(type==='expressions') return expressionName(expressionKeys[index]);
    if(type==='motion') return t('动作采样 ')+(index+1)+'/6';
    return t(label);
  });
  return labels.map((label, index) => {
    const detail = type === 'expressions' && expressionDetails(data, expressionKeys[index]);
    const duration = type === 'motion' ? 0.55 : type === 'expressions' ? 1.4 : 2;
    const crop = { cols, rows: Math.ceil(labels.length / cols), index };
    return { kind: 'image', label, url: file.url, description: detail || purpose, duration, crop };
  });
}

function stepFor(issue, steps) {
  const desired = /Upper_Lash|Eye_Lash|Eyes_Brows/.test(issue.original) ? 'eye_closeup_diff.png'
    : /^Motif /.test(issue.original) ? 'garment_details_sheet.png' : null;
  let index = desired ? steps.findIndex(step => step.asset === desired && (!step.view || step.view === issue.view)) : -1;
  if (issue.view && index < 0) {
    index = steps.findIndex(step => step.view === issue.view && step.kind === 'image');
    if (index < 0) index = steps.findIndex(step => step.view === issue.view);
  }
  if (index >= 0) issue.stepIndex = index;
}

const gateFields = {
  face: 'face_likeness/face_likeness_report', body: 'body_likeness/body_likeness_report',
  silhouette: 'silhouette/silhouette_report', texture: 'textures/texture_report',
  audit: 'audit', pbr: 'pbr_audit', verify: 'verify_report', geometry: 'geometry', viewer: 'viewer'
};
function gateEntry(gate, id) {
  const key = gateFields[id];
  const summary = gate?.reports?.[key] || gate?.gates?.[key];
  if (record(summary)) return summary;
  const tag = { face: 'face', silhouette: 'silhouette', texture: 'details' }[id];
  if (tag && gate?.[tag + 'Status']) {
    return { status: gate[tag + 'Status'], failures: gate[tag + 'Failures'] };
  }
}

function makeItem(id, report, fallback, titleKey = id) {
  const [title, group, purpose] = presets[titleKey].map(t);
  const invalid = report && (!record(report.data) || report.error);
  const data = report?.data || fallback?.data;
  const messages = [...list(data?.failures), ...list(data?.errors)];
  for (const diff of list(data?.preservation_diffs)) {
    if (!messages.some(msg => typeof msg === 'string' && msg.endsWith(diff))) messages.push(diff);
  }
  const issues = messages.map(explainIssue);
  const warnings = list(data?.warnings).map(explainIssue);
  let status = invalid ? 'error' : outcome(data);
  if (!invalid && status === 'manual' && !data?.status && fallback) status = outcome(fallback.data);
  const issueCount = Math.max(issues.length, count(data?.failures) + count(data?.errors));
  const warningCount = Math.max(warnings.length, count(data?.warnings));
  const summary = {
    error: t('报告无法读取'), missing: t('未找到检测报告'), skipped: t('此项已跳过'),
    manual: t('待人工确认'), pass: t('报告通过'), fail: t('报告未通过'), warning: t('报告包含警告')
  }[status];
  return {
    id, title, group, purpose, status, issues, warnings, steps: [], source: pathOf(report || fallback),
    issueCount, warningCount,
    summary: [issueCount ? issueCount + (language==='en' && issueCount===1?' issue':t(' 项问题')) : summary,
      warningCount ? warningCount + (language==='en' && warningCount===1?' warning':t(' 条警告')) : ''].filter(Boolean).join(' · ')
  };
}

function fileFinder(files) {
  // Never substitute an old source comparison, a mask or an arbitrary trial for the active render.
  const byName = new Map();
  for (const file of files) {
    const path = pathOf(file);
    const match = path.match(/(?:^|\/)qa\/stage\d+(?:-[^/]+)?\/(.+)$/);
    const name = match?.[1] || path.replace(/^qa\//, '');
    if (!byName.has(name)) byName.set(name, file);
  }
  return (...names) => names.map(name => byName.get(name)).find(Boolean);
}

function renderSteps(id, assets, purpose, report) {
  const { get, ref, render, sheet } = assets;
  const steps = [];
  const addEvidence = (name, label, view, folder) => {
    const file = get(...folder.map(dir => dir + '/' + name), name);
    if (file) steps.push({ ...image(file, label, purpose, view), asset: name });
  };
  if (id === 'face') steps.push(demo('face', t('面部定位'), purpose));
  if (id === 'body') steps.push(demo('turn', t('全身旋转'), purpose));
  if (id === 'texture') steps.push(demo('focus', t('服饰特写'), purpose, { shot: 'costume' }));
  const areas = id === 'face' ? ['head'] : id === 'texture' ? ['body'] : ['head', 'body'];
  for (const area of areas) {
    for (const side of Object.keys(directions)) {
      if (id === 'face' && side === 'back') continue;
      if (id === 'body' && area === 'head' && side !== 'back') continue;
      const view = area + '_' + side;
      const source = ref(view, id);
      const model = render(view);
      const name = viewName(view);
      if (source && model) {
        const step = { kind: 'comparison', view, label: name + wordSpace() + t('对照'), description: purpose,
          urls: [source.url, model.url], duration: 3.2 };
        if (id === 'silhouette' && assets.quality !== 'stale') {
          const file = 'diff_' + view + '.png';
          const plate = get('silhouette/' + file, 'ortho_silhouette/' + file, file);
          if (plate) step.plate = plate.url;
          const stats = report?.data?.views?.[view];
          if (Number.isFinite(stats?.iou) && !stats.grid_width_px) step.legacy = true;
        }
        steps.push(step);
      } else if (model) {
        steps.push(image(model, name + t('渲染'), purpose, view));
      }
      if (id === 'face') {
        const dirs = ['face_likeness', 'ortho_face_likeness'];
        addEvidence('face_diff_' + view + '.png', name + t('差异'), view, dirs);
        if (side === 'front') addEvidence('eye_closeup_diff.png', t('眼周特写'), view, dirs);
      } else if (id === 'silhouette') {
        addEvidence('diff_' + view + '.png', name + t('轮廓差异'), view, ['silhouette', 'ortho_silhouette']);
      } else if (id === 'body') {
        const file = area === 'head' ? 'back_hair_diff.png' : 'body_likeness_diff_' + side + '.png';
        addEvidence(file, name + t('差异'), view, ['body_likeness', 'ortho_body_likeness']);
      } else {
        addEvidence('texture_detail_diff_' + side + '.png', name + t('纹理差异'), view, ['textures']);
      }
    }
  }
  if (id === 'texture') {
    addEvidence('garment_details_sheet.png', t('服装图案对照'), undefined, ['textures']);
    addEvidence('texture_atlas_review.png', t('贴图展开图'), undefined, ['textures']);
    steps.push(...frames('garment', sheet('garment'), t('放大渲染画面，观察每个区域的材质细节。')));
  }
  return steps;
}

function verifySteps(item, data, assets, version) {
  const modes = list(data?.modes);
  const stage = Number(version.stage);
  const { steps, purpose } = item;
  const has = key => modes.includes(key);
  const show = (key, description = purpose) => steps.push(...frames(key, assets.sheet(key), description, data));
  const vrm = data?.hasVrm !== false && (data?.hasVrm || list(version.models).some(f => /\.vrm$/i.test(pathOf(f))));
  if (has('rig') || (stage === 5 && vrm)) {
    steps.push(demo('skeleton', t('人体骨架'), t('骨架控制四肢关节和脊柱。')));
    for (const [pose, [label, explanation]] of Object.entries(poses)) {
      steps.push(demo('rig', t(label), t(explanation), { pose }));
    }
    if (has('rig')) show('rig', t(presets.rig[2]));
  }
  if (has('expressions') || (stage === 6 && vrm)) {
    for (const expression of ['blink', 'happy', 'angry', 'sad', 'surprised', 'aa', 'lookLeft', 'lookRight',
      'lookUp', 'lookDown', 'happy+blink', 'happy+lookLeft', 'surprised+aa']) {
      steps.push(demo('expressions', expressionName(expression), t(presets.expressions[2]), { expression }, 2.4));
    }
    if (has('expressions')) {
      if (assets.sheet('expressions')) show('expressions', t(presets.expressions[2]));
      else for (const key of expressionKeys) {
        const description = expressionDetails(data, key);
        if (description) steps.push({ kind: 'text', label: expressionName(key), description, duration: 2 });
      }
    }
  }
  if (has('motion') || (stage === 7 && vrm)) {
    steps.push(demo('motion', t('行走示范'), t(presets.motion[2]), {}, 5));
    for (const clip of list(version.clips)) {
      if (clip?.url) steps.push({ ...demo('clip', t('项目动作'), t('使用项目中的动作文件演示，不是测试录像。'), {}, 6), url: clip.url });
    }
    if (has('motion')) show('motion', t(presets.motion[2]));
  }
  if (has('stage4') || stage === 4) {
    steps.push(demo('light', t('光照旋转'), t(presets.stage4[2]), {}, 5));
    if (has('stage4')) {
      show('light', t(presets.stage4[2]));
      show('ortho', t('查看四个方向的无透视渲染图。'));
      show('perspective', t('使用不同观察角度和远近，检查立体轮廓。'));
      show('oblique', t('从高角度斜俯视角观察面部的脸颊弧度、视线与高光位置。'));
    }
  }
  if (has('clay') || stage === 3) {
    steps.push(demo('wire', t('网格结构'), t(presets.clay[2])));
    if (has('clay')) {
      show('clay', t(presets.clay[2]));
      show('clayOblique', t('从高角度斜俯视角观察未着色面部的脸颊饱满度与发束轮廓。'));
    }
  }
  if (has('strip')) show('strip', t('隐藏服装后，观察体型、四肢与脚部形态。'));
  if (has('ortho') && !has('stage4')) {
    for (const area of ['head', 'body']) {
      for (const side of Object.keys(directions)) {
        const view = area + '_' + side;
        const file = assets.render(view);
        if (file) steps.push(image(file, viewName(view), purpose, view));
      }
    }
  }
  if (has('rig') && list(data.missingBones).length) item.summary = t('缺少 ') + data.missingBones.length + t(' 个骨骼');
  if (has('expressions') && list(data.missingExpressions).length) item.summary = t('缺少 ') + data.missingExpressions.length + t(' 个表情');
}

export function buildQA(version = {}, reports = []) {
  const stage = Number(version.stage);
  const lookup = fileFinder(list(reports));
  const images = list(version.images).filter(file => file?.url);
  const get = fileFinder(images.filter(f => !f.ref));
  const gate = lookup('gate.json');
  const audit = lookup('audit.json', 'assembled_audit.json') ||
    (stage === 8 ? lookup('preservation_report.json', 'preservation.json') : undefined);
  const modeDir = { 3: 'clay', 5: 'rig', 6: 'expressions', 7: 'motion' }[stage];
  const verify = lookup('verify_report.json', 'ortho/verify_report.json') ||
    (modeDir ? lookup(modeDir + '/verify_report.json') : undefined);
  const verifyData = verify?.data;
  const files = Array.isArray(verifyData?.files) ? new Set(verifyData.files) : null;
  const directory = pathOf(verify).replace(/verify_report\.json$/, '');
  const output = name => {
    if (files && !files.has(name)) return undefined;
    if (verify && directory) return images.find(f => !f.ref && pathOf(f) === directory + name);
    return get(name, 'ortho/' + name);
  };
  function ref(view, id) {
    const options = images.filter(f => f.ref && ['png', 'jpg', 'jpeg', 'webp'].some(ext => ends(f, view + '.' + ext)));
    return options.find(f => f.refType === id) || options.find(f => !f.refType || f.refType === 'default');
  }
  const assets = { get, ref, quality: version.quality, render: view => output(view + '.png'), sheet: key => output(sheets[key][0]) };
  const items = [];
  const add = (id, report, titleKey) => {
    const fallback = gateEntry(gate?.data, id);
    const item = makeItem(id, report, fallback ? { path: gate.path, data: fallback } : null, titleKey);
    const inspected = report?.data?.metrics?.file ?? report?.data?.report?.file;
    if (typeof inspected === 'string' && inspected) item.purpose += t(' 检测文件：') + inspected;
    items.push(item);
    return item;
  };
  if (stage === 1) {
    const check = lookup('check.json') || lookup('measurements.json');
    const item = add('intake', check);
    if (Number.isFinite(check?.data?.jointCount)) item.summary = check.data.jointCount + t(' 个关节标记');
    if (list(version.models).length) item.steps.push(demo('proportions', t('身高与关节'), item.purpose));
    for (const [suffix, label] of [['', t('正面')], ['-joints', t('关节位置')], ['-right', t('侧面')], ['-back', t('背面')], ['-oblique', t('斜视')]]) {
      const file = get('desktop' + suffix + '.png', 'mobile' + suffix + '.png');
      if (file) item.steps.push(image(file, label, item.purpose));
    }
  } else if (stage === 2) {
    const registration = lookup('registration.json');
    const check = lookup('check.json');
    const item = add('views', check || registration);
    const spread = check?.data?.eyeSpreadMm ?? registration?.data?.eyeSpreadMm;
    if (Number.isFinite(spread)) item.summary = t('眼位高度差 ') + number(spread) + ' mm';
    for (const area of ['head', 'body']) {
      for (const side of Object.keys(directions)) {
        const view = area + '_' + side;
        const source = ref(view, 'default') || get(view + '.png');
        if (source) item.steps.push(image(source, viewName(view) + wordSpace() + t('参考图'), item.purpose, view));
      }
    }
  }

  const priors = stage===3 && lookup('face_priors/face_priors_report.json');
  if (priors) {
    const item=add('priors',priors);
    const target=get('face_priors/face_targets.png');
    const overlay=get('face_priors/face_prior_overlay.png');
    if (target && priors.data?.phase!=='input') item.steps.push(image(target,t('原画轮廓标注'),item.purpose));
    if (overlay && priors.data?.phase==='bare_head') {
      item.steps.push(image(overlay,t('下巴锁定叠图'),item.purpose));
      for(const issue of item.issues) issue.stepIndex=item.steps.length-1;
    }
  }

  const visuals = {
    face: ['face_likeness/face_likeness_report.json', 'ortho_face_likeness/face_likeness_report.json', 'face_likeness_report.json'],
    body: ['body_likeness/body_likeness_report.json', 'ortho_body_likeness/body_likeness_report.json', 'body_likeness_report.json'],
    texture: ['textures/texture_report.json', 'texture_report.json'],
    silhouette: ['silhouette/silhouette_report.json', 'ortho_silhouette/silhouette_report.json', 'silhouette_report.json']
  };
  for (const [id, names] of Object.entries(visuals)) {
    const report = lookup(...names);
    if (report || gateEntry(gate?.data, id) || stage === 4 || (stage === 3 && id !== 'body')) {
      const item = add(id, report);
      item.steps = renderSteps(id, assets, item.purpose, report);
    }
  }

  if (stage >= 3 || audit) {
    const item = add('audit', audit, stage === 8 ? 'preservation' : 'audit');
    const m = audit?.data?.metrics;
    if (!item.issueCount && Number.isFinite(m?.tris)) item.summary = number(m.tris) + t(' 个三角面');
    item.steps.push(demo('wire', t('查看网格'), item.purpose));
    if (stage >= 5) item.steps.push(demo('skeleton', t('骨骼位置'), t(presets.rig[2])));
  }
  const other = [
    ['pbr', lookup('pbr_audit.json')], ['geometry', lookup('geometry.json')],
    ['topology', lookup('assembled_topology.json', 'topology.json')]
  ];
  for (const [id, report] of other) {
    if (report || gateEntry(gate?.data, id)) {
      const item = add(id, report);
      if (id === 'pbr') {
        // The separate PBR audit targets a GLB, not a light sweep on the active VRM.
        const m = report?.data?.metrics;
        const metrics = [
          [t('材质总数'), m?.materials], [t('带 ORM 贴图'), m?.pbr_orm_materials],
          [t('带法线贴图'), m?.normal_mapped_materials], [t('MToon 材质'), m?.mtoon_materials]
        ].filter(([, n]) => Number.isFinite(n)).map(([label, n]) => label + ' ' + number(n));
        const file = typeof m?.file === 'string' && m.file ? m.file : t('报告未标注文件名');
        const description = file + t('：') + (metrics.join(' · ') || item.summary);
        item.steps.push({ kind: 'text', label: t('PBR 材质报告'), description, duration: 5 });
      } else {
        const parts = report?.data?.assembled?.parts;
        if (id === 'geometry' && record(parts)) {
          item.title = t('模型部件');
          item.purpose = t('查看组合模型中各个部件的网格分布。');
          item.summary = Object.keys(parts).length + t(' 个部件');
        }
        item.steps.push(demo('wire', item.title, item.purpose));
      }
    }
  }
  const clearance = lookup('clearance.json', 'clearance_report.json');
  const distances = clearance?.data || gate?.data?.geometry?.assembled;
  if (clearance || Number.isFinite(distances?.staticIntersections)) {
    const item = add('clearance', clearance || { path: gate.path, data: { failures: gate.data.clearanceFailures } });
    if (Number.isFinite(distances?.staticIntersections)) item.summary = t('静态相交 ') + distances.staticIntersections + t(' 处');
    const mm = distances?.minOuterClearanceMm;
    if (Number.isFinite(mm)) item.summary += t(' · 外层最小间距 ') + number(mm) + ' mm';
    item.steps.push(demo('focus', t('衣物与身体'), item.purpose, { shot: 'costume' }));
  }

  if (verify || gateEntry(gate?.data, 'verify') || (stage >= 3 && stage <= 7)) {
    const title = ['motion', 'expressions', 'rig', 'stage4', 'clay'].find(key => list(verifyData?.modes).includes(key));
    const item = add('verify', verify, title || ['verify', 'verify', 'verify', 'clay', 'stage4', 'rig', 'expressions', 'motion'][stage]);
    verifySteps(item, verifyData, assets, version);
  }
  const hair = lookup('segments/verify_report.json') || (list(verifyData?.modes).includes('hair_segments') && verify);
  const hairSheet = get('segments/stage3_hair_segments.png', 'stage3_hair_segments.png');
  if (stage === 3 || hair || hairSheet) {
    const item = add('hair', hair || null);
    item.steps.push(demo('hair', t('头发分区'), t('仅演示当前模型可分离的头发。合并后的模型可能与分区检查图不同。'), {}, 6));
    if (hairSheet) item.steps.push(image(hairSheet, t('头发分区总览'), item.purpose));
    for (const [key, label] of [['front', t('前发')], ['side', t('侧发')], ['back', t('后发')], ['top', t('头顶')]]) {
      const side = key === 'back' ? 'back' : key === 'side' ? 'left' : 'front';
      const name = 'hair_segments/' + key + '/head_' + side + '.png';
      const file = get(name, 'segments/' + name);
      if (file) item.steps.push(image(file, label, item.purpose));
    }
  }
  const validator = verify && directory
    ? list(reports).find(f => pathOf(f) === directory + 'gltf_validator.json')
    : lookup('gltf_validator.json', 'ortho/gltf_validator.json');
  const validated = verifyData?.gltfValidator;
  if (validator || record(validated)) {
    const skipped = validated?.skipped;
    const report = skipped || !validator ? { path: verify.path, data: validated } : validator;
    const item = add('validator', report);
    // verify_avatar writes report.issues directly; other exporters wrap it in {issues}.
    const details = validator ? (validator.data?.issues ?? validator.data) : validated;
    if (!skipped && !validator?.error && Number.isSafeInteger(details?.numErrors) && details.numErrors >= 0) {
      item.summary = details.numErrors + t(' 个错误 · ') + (details.numWarnings ?? t('未知')) + t(' 个警告');
      item.issues = list(details.messages).filter(m => m?.severity === 0).map(explainIssue);
      item.warnings = list(details.messages).filter(m => m?.severity === 1).map(explainIssue);
      item.issueCount = details.numErrors;
      item.warningCount = count(details.numWarnings);
      if (item.status === 'manual') {
        if (item.issueCount || item.issues.length) item.status = 'fail';
        else if (item.warningCount || item.warnings.length) item.status = 'warning';
        else if (validator && details.numWarnings === 0 && Array.isArray(details.messages)
                 && (!verify || (validated?.reportPath && validated.numErrors === 0 && validated.numWarnings === 0))) {
          item.status = 'pass';
        }
      }
    }
  }
  const viewer = lookup('viewer/viewer.json', 'viewer.json');
  if (viewer || gateEntry(gate?.data, 'viewer')) {
    const item = add('viewer', viewer);
    for (const [key, label] of [['body', t('全身')], ['face', t('面部')], ['costume', t('服装')], ['shoes', t('鞋履')], ['pbr', 'PBR']]) {
      for (const device of ['desktop', 'mobile']) {
        const file = get('viewer/' + device + '-' + key + '.png');
        if (file) item.steps.push(image(file, label + (device === 'mobile' ? t(' · 手机') : t(' · 桌面')), item.purpose));
      }
    }
  }
  for (const item of items) {
    if (!item.steps.length) item.steps.push({ kind: 'text', label: item.title, description: item.summary, duration: 3 });
    for (const issue of [...item.issues, ...item.warnings]) stepFor(issue, item.steps);
  }
  return { items, status: gate && !record(gate.data) ? 'error' : outcome(gate?.data), source: pathOf(gate) };
}
