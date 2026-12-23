import test from 'node:test';
import assert from 'node:assert/strict';
import { buildQA } from '../qa_reader.mjs';
import { expressionKeys, expressionName, sheets } from '../qa_presets.mjs';
import { expressionAt } from '../poses.mjs';
import { sanitizePngFilename } from '../renderer.mjs';

const file = (path, extra) => ({ path, url: '/asset/' + path, ...extra });
const report = (name, data) => file(name + '.json', { data });
const version = (stage, images = []) => ({ stage, images, models: [file('avatar.vrm')] });
const item = (result, id) => result.items.find(i => i.id === id);

test('validator understands the flat file emitted by verify_avatar and the nested form', () => {
  for (const nested of [false, true]) {
    const read = (numErrors, numWarnings, messages) => {
      const issues = {numErrors, numWarnings, messages};
      const summary = {skipped:false, numErrors, numWarnings, reportPath:'gltf_validator.json'};
      const qa = buildQA(version(4), [
        report('verify_report', {ok:!numErrors, modes:[], gltfValidator:summary}),
        report('gltf_validator', nested ? {issues} : issues),
      ]);
      return item(qa,'validator');
    };
    const problem = read(1,1,[{severity:0,message:'bad accessor'}, {severity:1,message:'unused UV'}]);
    assert.equal(problem.status,'fail');
    assert.equal(problem.issues[0].original,'bad accessor');
    assert.equal(problem.warnings[0].original,'unused UV');
    assert.equal(read(0,0,[]).status,'pass');
    assert.equal(read(0,1,[{severity:1,message:'unused UV'}]).status,'warning');
  }
});

test('no validator pass from a missing or incomplete file, nor a stale file on skip', () => {
  const summary = report('verify_report',{ok:false, gltfValidator:{skipped:false,numErrors:0,numWarnings:0}});
  for (const extra of [[], [report('gltf_validator',{})], [{path:'gltf_validator.json',error:true}]]) {
    assert.notEqual(item(buildQA(version(4),[summary,...extra]),'validator').status,'pass');
  }
  const skip = report('verify_report',{ok:true,gltfValidator:{skipped:true}});
  const stale = report('gltf_validator',{numErrors:0,numWarnings:0,messages:[]});
  assert.notEqual(item(buildQA(version(4),[summary,stale]),'validator').status,'pass');
  assert.equal(item(buildQA(version(4),[skip,stale]),'validator').status,'skipped');
});

test('Stage 4: preserve raw failures, localize the correct issue evidence and use matched references', () => {
  const failure = 'head_front [Upper_Lash_Shape]: upper lash silhouette IoU 0.419 < 0.440 (upper eyeliner arch)';
  const path = 'build/head04/build/qa/stage4/';
  const assets = [
    file('views/head_front.png', { ref: true, refType: 'default' }),
    file('views/mask-registered/face/head_front.png', { ref: true, refType: 'face' }),
    file(path + 'masks/head_front.png'), file(path + 'head_front.png'),
    file(path + 'face_likeness/eye_closeup_diff.png'),
    file(path + 'face_likeness/face_diff_head_front.png')
  ];
  const qa = buildQA(version(4, assets), [
    report(path + 'gate', { status: 'FAIL', reports: { audit: { status: 'PASS' } }, approved: false }),
    report(path + 'face_likeness/face_likeness_report', { status: 'FAIL', failures: [failure] }),
    report(path + 'verify_report', { ok: true, modes: ['ortho'], files: ['head_front.png'] })
  ]);
  assert.equal(qa.status, 'fail');
  const face = item(qa, 'face');
  assert.equal(face.status, 'fail');
  assert.equal(face.issues[0].original, failure);
  assert.match(face.issues[0].label, /睫毛/);
  assert.match(face.issues[0].description, /41.9%.*44/);
  assert.equal(face.steps[face.issues[0].stepIndex].url, assets[4].url);
  assert.deepEqual(face.steps.find(s => s.kind === 'comparison').urls, [assets[1].url, assets[3].url]);
  assert.equal(item(qa, 'audit').status, 'pass');
  assert.equal(item(qa, 'verify').status, 'pass');
});

test('Never infer a pass from the model, approval, pictures, zero warnings, or demonstration', () => {
  const input = { ...version(4, [file('eye_closeup_diff.png')]), approved: true };
  const qa = buildQA(input, [report('audit', { failures: [] }),
    report('verify_report', { ok: true, modes: [], gltfValidator: { skipped: true } })]);
  assert.equal(qa.status, 'missing');
  assert.equal(item(qa, 'face').status, 'missing');
  assert.notEqual(item(qa, 'audit').status, 'pass');
  assert.equal(item(qa, 'validator').status, 'skipped');
  assert.equal(item(qa, 'texture').status, 'missing');
  assert.doesNotThrow(() => buildQA(version(8), [{ path: 'audit.json', error: 'failed' }]));
});

test('Stage 1 and 2: play measurement images and reference views without a model', () => {
  const intake = buildQA({ stage: 1, images: [file('desktop-joints.png')] },
    [report('check', { status: 'pass', jointCount: 54 })]);
  assert.equal(intake.items[0].status, 'pass');
  assert.match(intake.items[0].summary, /54/);
  assert.ok(intake.items[0].steps.some(s => s.kind === 'image'));
  const refs = ['head_front', 'body_right'].map(name => file('views/' + name + '.png', { ref: true }));
  const register = buildQA({ stage: 2, images: refs }, [report('registration', { eyeSpreadMm: 1.2 })]);
  assert.deepEqual(register.items[0].steps.map(s => s.url), refs.map(i => i.url));
  assert.notEqual(register.items[0].status, 'pass');
});

test('Stage 3: approved and original view comparisons are not interchangeable', () => {
  const qa = buildQA(version(3), [report('gate', {
    status: 'awaiting_user_confirmation', geometry: { assembled: { staticIntersections: 0 } },
    faceStatus: 'PASS', faceFailures: [], originalComparison: { faceFailures: ['old issue'] }
  }), report('source_face_likeness/face_likeness_report', { status: 'FAIL', failures: ['old issue'] })]);
  assert.equal(qa.status, 'manual');
  assert.equal(item(qa, 'face').status, 'pass');
  assert.deepEqual(item(qa, 'face').issues, []);
  assert.match(item(qa, 'clearance').summary, /0/);
});

for (const [stage, mode, sheet, frames, cols, preset] of [
  [5, 'rig', 'stage5_rig_stress.png', 8, 4, 'rig'],
  [6, 'expressions', 'stage6_expressions_sheet.png', 46, 7, 'expressions'],
  [7, 'motion', 'stage7_motion_sheet.png', 6, 3, 'motion']
]) {
  test('Stage ' + stage + ': separate official grid frames from demonstration', () => {
    const qa = buildQA(version(stage, [file(sheet)]), [
      report('verify_report', { ok: false, modes: [mode], files: [sheet], errors: ['render failed'],
        expressionDeltas: { 'blink@1.0': { passed: false, changedPixels: 0 } } })
    ]);
    const verify = item(qa, 'verify');
    assert.equal(verify.status, 'fail');
    const images = verify.steps.filter(s => s.crop);
    assert.equal(images.length, frames);
    assert.deepEqual(images.at(-1).crop, { cols, rows: Math.ceil(frames / cols), index: frames - 1 });
    assert.ok(verify.steps.some(s => s.kind === 'demo' && s.preset === preset));
    assert.ok(verify.steps.every(s => s.duration > 0 && s.description));
    if (stage === 6) assert.ok(images.some(s => s.description.includes('0 像素')));
  });
}

test('Skipped modes and old files absent from verify_report never appear as actual output', () => {
  const qa = buildQA(version(7, [file('stage7_motion_sheet.png')]),
    [report('verify_report', { ok: true, hasVrm: false, modes: [], files: [] })]);
  assert.equal(item(qa, 'verify').steps.some(s => s.crop || s.preset === 'motion'), false);
});

test('Stage 8: do not duplicate preservation failures or infer preservation from an empty array', () => {
  const msg = 'Preserved mesh weights changed: Face';
  const qa = buildQA(version(8), [report('audit', { status: 'FAIL', failures: ['[PRESERVATION:all] ' + msg],
    preservation_diffs: [msg] })]);
  assert.equal(item(qa, 'audit').issues.length, 1);
  assert.match(item(qa, 'audit').issues[0].description, /权重/);
});

test('Use Stage 2 check verdict with measurement evidence, including non-PNG references', () => {
  const qa = buildQA({ stage: 2, images: [file('views/body_left.jpg', { ref: true })] },
    [report('registration', { eyeSpreadMm: 2.1 }), report('check', { status: 'PASS' })]);
  assert.equal(qa.items[0].status, 'pass');
  assert.equal(qa.items[0].steps[0].url, '/asset/views/body_left.jpg');
  assert.match(qa.items[0].summary, /2\.1/);
});

test('Keep per-mode verification output and source masks apart on snapshot and alternate paths', () => {
  const prefix = 'qa/rig/';
  const imageName = 'stage5_rig_stress.png';
  const qa = buildQA(version(5, [file(prefix + imageName), file('qa/' + imageName)]),
    [report(prefix + 'verify_report', { ok: true, modes: ['rig'], files: [imageName] })]);
  const verify = item(qa, 'verify');
  assert.equal(verify.status, 'pass');
  assert.equal(verify.steps.find(s => s.crop).url, '/asset/' + prefix + imageName);
});

test('Never identify a missing or corrupted validation file as a successful check', () => {
  const qa = buildQA(version(4), [report('gate', { gates: { audit: { status: 'PASS' } } }),
    {path: 'audit.json', error: 'Unreadable'}, report('verify_report', { ok: true, modes: ['stage4'], files: [] })]);
  assert.equal(item(qa, 'audit').status, 'error');
  assert.equal(item(qa, 'verify').status, 'pass');
  assert.equal(item(qa, 'verify').steps.some(s => s.kind === 'image'), false);
});

test('Render expression measurements even with no sheet, without faking actual images', () => {
  const qa = buildQA(version(6), [report('verify_report', {ok: false, modes: ['expressions'],
    expressionDeltas: { 'blink@1.0': { passed: false, changedPixels: 0 } }, files: [] })]);
  assert.ok(item(qa, 'verify').steps.some(s => s.kind === 'text' && s.description.includes('0 像素')));
});

test('A stage-8 standalone preservation report is explicitly bound to its own findings', () => {
  const qa = buildQA(version(8), [report('qa/preservation_report', { status: 'FAIL',
    preservation_diffs: ['Material changed unexpectedly'] })]);
  assert.equal(item(qa, 'audit').status, 'fail');
  assert.match(item(qa, 'audit').issues[0].description, /材质/);
});

test('A GLB audit alongside a VRM is explained as report data, not an MToon lighting demo', () => {
  const qa = buildQA(version(4), [
    report('audit', { status: 'PASS', metrics: { file: 'avatar.vrm' } }),
    report('pbr_audit', { status: 'PASS', metrics: {
      file: 'avatar.glb', materials: 15, pbr_orm_materials: 14, normal_mapped_materials: 14, mtoon_materials: 0
    } })
  ]);
  assert.match(item(qa, 'audit').purpose, /avatar\.vrm/);
  const pbr = item(qa, 'pbr');
  assert.match(pbr.purpose, /avatar\.glb/);
  assert.deepEqual(pbr.steps.map(s => s.kind), ['text']);
  assert.match(pbr.steps[0].description, /avatar\.glb.*15.*14.*14.*MToon.*0/);
});

test('A mesh inventory is not a preservation verdict; label actual topology file', () => {
  const qa = buildQA(version(3), [
    report('assembled_topology', { status: 'PASS', report: { file: 'assembled.glb' } }),
    report('geometry', { assembled: { parts: { Face: { triangles: 90 } } } })
  ]);
  assert.match(item(qa, 'topology').purpose, /assembled\.glb/);
  const geometry = item(qa, 'geometry');
  assert.equal(geometry.status, 'manual');
  assert.match(geometry.summary, /1 个部件/);
  assert.doesNotMatch(geometry.title, /一致性/);
});

test('Quarter-step blink keys and high-angle oblique face sheets stay aligned with verify_avatar', () => {
  assert.deepEqual(expressionKeys.slice(0, 6), [
    'neutral', 'blink@0.25', 'blink@0.5', 'blink@0.75', 'blink@1.0', 'blink@1.0(45)'
  ]);
  assert.match(expressionName('blink@0.25'), /25%/);
  assert.match(expressionName('blink@0.75'), /75%/);
  assert.equal(sheets.clayOblique[0], 'stage3_oblique_face.png');
  assert.equal(sheets.clayOblique[1], 3);
  assert.equal(sheets.clayOblique[2].length, 6);
  assert.equal(sheets.oblique[0], 'stage4_oblique_face.png');
  assert.equal(sheets.oblique[1], 3);
  assert.equal(sheets.oblique[2].length, 6);

  const qa3 = buildQA(version(3, [file('stage3_clay_wireframe.png'), file('stage3_oblique_face.png')]), [
    report('verify_report', { ok: true, modes: ['clay'], files: ['stage3_clay_wireframe.png', 'stage3_oblique_face.png'] })
  ]);
  const clayCrops = item(qa3, 'verify').steps.filter(s => s.crop && s.url.endsWith('stage3_oblique_face.png'));
  assert.equal(clayCrops.length, 6);
  assert.deepEqual(clayCrops[5].crop, { cols: 3, rows: 2, index: 5 });

  const qa4 = buildQA(version(4, [file('stage4_oblique_face.png')]), [
    report('verify_report', { ok: true, modes: ['stage4'], files: ['stage4_oblique_face.png'] })
  ]);
  const s4Crops = item(qa4, 'verify').steps.filter(s => s.crop && s.url.endsWith('stage4_oblique_face.png'));
  assert.equal(s4Crops.length, 6);
  assert.deepEqual(s4Crops[0].crop, { cols: 3, rows: 2, index: 0 });
});

test('expressionAt strips trailing angle annotations and sanitizePngFilename blocks Windows device names', () => {
  const values = {};
  const mockVrm = {
    expressionManager: { setValue(k, v) { values[k] = v; } }
  };
  expressionAt(mockVrm, 0.5, 'blink@1.0(45)+happy@0.5(-45)+aa(45)', ['blink', 'happy', 'aa']);
  assert.equal(values.blink, 1);
  assert.equal(values.happy, 0.5);
  assert.equal(values.aa, 1);

  assert.equal(sanitizePngFilename('CON'), '_CON.png');
  assert.equal(sanitizePngFilename('lpt9.vrm'), '_lpt9.png');
  assert.equal(sanitizePngFilename('aux.test.glb'), '_aux.test.png');
  assert.equal(sanitizePngFilename('hero . . '), 'hero.png');
  assert.equal(sanitizePngFilename('   ...   '), 'avatar.png');
});
