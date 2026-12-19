import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, symlink, rm, readFile, rename } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { startServer } from '../../skills/qinglong-cpp3dmodeling-skills/preview/preview_server.mjs';

const sha = text => createHash('sha256').update(text).digest('hex');

async function fixture(t) {
  const tmp = await mkdtemp(join(tmpdir(), 'preview-qa-'));
  const root = join(tmp, 'model');
  await mkdir(root);
  const app = await startServer(root);
  t.after(async () => {
    await app.close();
    await rm(tmp, { recursive: true, force: true });
  });
  const put = async (file, value) => {
    const name = join(root, file);
    await mkdir(dirname(name), { recursive: true });
    await writeFile(name, typeof value === 'string' ? value : JSON.stringify(value));
  };
  const get = (path, init) => fetch(new URL(path, app.url), init);
  const state = async (id = '') => {
    const res = await get('/api/state?version=' + encodeURIComponent(id));
    assert.equal(res.status, 200);
    return res.json();
  };
  return { root, put, get, state, url: app.url };
}

test('active branch, historical version and model changes stay isolated', async t => {
  const { root, put, get, state } = await fixture(t);
  const candidate = 'stage-4-candidate-04';
  const model = 'build/head04/build/stage4_assembled.vrm';
  const gate = 'build/head04/build/qa/stage4/gate.json';
  const png = 'build/head04/views/head_front.png';
  const snapshot = 'state/snapshots/stage-4/candidate-04';
  const files = { [model]: 'current', [gate]: '{"status":"FAIL"}', [png]: 'pixels' };
  for (const [file, content] of Object.entries(files)) {
    await put(file, content);
    await put(snapshot + '/' + file, content);
  }
  await put('build/stage4_assembled.vrm', 'wrong');
  await put('build/qa/stage4/gate.json', { status: 'PASS' });
  const declared = {
    activeStage: 4, stage4: { candidate, gate },
    snapshots: { [candidate]: { path: snapshot, sha256:
      Object.fromEntries(Object.entries(files).map(([p, data]) => [p, sha(data)])) } },
  };
  await put('state/pipeline_state.json', { ...declared, stage4: { candidate, gate: 'build/qa/stage4/gate.json' } });
  assert.equal((await get('/api/state')).status, 503, 'never switch candidates on a partial state change');
  await put('state/pipeline_state.json', declared);
  const current = (await state()).versions.find(v => v.detailed);
  assert.equal(current.quality, 'verified');
  assert.equal(current.models[0].path, model);
  assert.equal((await (await get(current.reports[0].url)).json()).status, 'FAIL');
  assert.ok(current.images.find(img => img.ref && img.path === png));
  await put(model, '');
  assert.equal((await get('/api/state')).status, 503, 'ignore transient truncated writes');
  await put('replacement', 'new');
  await rename(join(root, 'replacement'), join(root, model));
  const next = (await state()).versions.find(v => v.detailed);
  assert.notEqual(current.models[0].rev, next.models[0].rev);
  assert.equal(next.quality, 'stale');
  assert.ok(!(await get(current.models[0].url)).ok);
  assert.equal(await (await get(next.models[0].url)).text(), 'new');
  const old = (await state('snapshot-' + candidate)).versions.find(v => v.detailed);
  assert.equal(old.quality, 'verified');
  assert.equal(await (await get(old.models[0].url)).text(), 'current');
  const original = await readFile(join(root, 'state/pipeline_state.json'));
  await put('state/pipeline_state.json', '{"active');
  assert.equal((await get('/api/state')).status, 503);
  await put('state/pipeline_state.json', original.toString());
  assert.equal((await state()).activeId, 'live-4');
  await put(snapshot + '/' + gate, { status: 'PASS' });
  const tampered = (await state(old.id)).versions.find(v => v.detailed);
  assert.equal(tampered.quality, 'stale');
  assert.equal(tampered.models[0].rev, old.models[0].rev);
});

test('canonical state supports snapshots, delivery, active stage and QA-only updates', async t => {
  const { state, put } = await fixture(t);
  assert.deepEqual((await state()).versions, []);
  const path = 'state/snapshots/stage-3/stage3_assembled.glb';
  await put(path, 'old');
  await put('build/stage7_release.vrm', 'new');
  await put('output/A.vrm', 'final');
  await put('state/pipeline_state.json', {
    character_name: 'A', active_stage: 7, approved_stages: [3],
    snapshots: { 'stage-3': { path, sha256: sha('old') } },
    canonical_outputs: { vrm: { path: 'output/A.vrm', sha256: sha('final') } },
  });
  const before = await state();
  assert.equal(before.project, 'A');
  assert.equal(before.activeId, 'live-7');
  assert.equal(before.versions.find(v => v.kind === 'output').models[0].path, 'output/A.vrm');
  assert.ok(before.versions.find(v => v.kind === 'snapshot').approved);
  await put('build/qa/stage7/verify_report.json', { ok: true });
  const after = (await state()).versions.find(v => v.detailed);
  assert.equal(after.models[0].rev, before.versions.find(v => v.detailed).models[0].rev);
  assert.notEqual(after.rev, before.versions.find(v => v.detailed).rev);
  assert.equal(after.quality, 'unverified');
});

test('local allowlist never exposes scripts, unknown paths or writes', async t => {
  const { root, state, get, put, url } = await fixture(t);
  await put('build/stage3_assembled.glb', 'test');
  await put('tools/preview.mjs', 'private');
  await put('build/qa/stage3/verify_report.json', { ok: true });
  const initial = (await state()).versions.find(v => v.detailed);
  assert.equal(initial.stage, 3);
  assert.equal((await get('/tools/preview.mjs')).status, 404);
  assert.equal((await get('/asset/tools/preview.mjs')).status, 404);
  assert.equal((await get('/api/state', { method: 'POST' })).status, 405);
  assert.equal((await get('/api/state', { headers: { Origin: 'https://example.com' } })).status, 403);
  const other = await startServer(root, { port: Number(new URL(url).port) });
  t.after(() => other.close());
  assert.notEqual(url, other.url);
});

test('versioned links are invalidated on a directory junction swap', async t => {
  const { root, state, get, put } = await fixture(t);
  await put('build/stage3_assembled.glb', 'test');
  await put('build/qa/stage3/verify_report.json', { ok: true });
  const initial = (await state()).versions.find(v => v.detailed);
  const dir = join(root, 'build/qa/stage3');
  const external = join(root, '../other');
  await mkdir(external);
  await writeFile(join(external, 'verify_report.json'), 'private');
  await rename(dir, dir + '-previous');
  try {
    await symlink(external, dir, process.platform === 'win32' ? 'junction' : 'dir');
  } catch (err) {
    if (err.code === 'EPERM') return t.skip('This environment cannot create a junction');
    throw err;
  }
  assert.ok(!(await get(initial.reports[0].url)).ok);
  assert.deepEqual((await state()).versions.find(v => v.detailed).reports, []);
});

test('a new model needs new QA, not an old pass; direct stage snapshots work without state', async t => {
  const { state, put } = await fixture(t);
  await put('build/stage5_rigged.vrm', 'first');
  await put('build/qa/stage5/verify_report.json', { ok: true });
  await put('state/snapshots/stage-4/model.vrm', 'historical');
  const before = await state();
  assert.equal(before.activeId, 'live-5');
  assert.equal(before.versions.find(v => v.kind === 'snapshot').models[0].name, 'model.vrm');
  await put('build/stage5_rigged.vrm', 'second');
  assert.equal((await state()).versions.find(v => v.detailed).quality, 'stale');
  await put('build/qa/stage5/verify_report.json', { ok: false });
  assert.equal((await state()).versions.find(v => v.detailed).quality, 'unverified');
});

test('historical comparisons prefer their own registered plates over raw project views', async t => {
  const { state, put } = await fixture(t);
  const path='state/snapshots/stage-3/candidate-01';
  const files={'build/stage3_assembled.glb':'mesh','views/registered/head_front.png':'aligned','views/head_front.png':'raw'};
  for (const [key,value] of Object.entries(files)) await put(path+'/'+key, value);
  const sha256=Object.fromEntries(Object.entries(files).map(([k,f])=>[k,sha(f)]));
  await put('state/pipeline_state.json', {qaViews:'views/depth-registered',
    snapshots:{'stage-3-candidate-01':{path,sha256}}});
  const snapshot=(await state('snapshot-stage-3-candidate-01')).versions.find(v=>v.detailed);
  assert.equal(snapshot.images.find(img=>img.ref).path,'views/registered/head_front.png');
});

test('reports bind to their own models, without inheriting unrelated GLB changes', async t => {
  const { state, put } = await fixture(t);
  const files = {
    'build/stage4_assembled.vrm': 'primary',
    'build/stage4_assembled.glb': 'pbr',
    'build/stage4_accessory.glb': 'not part of these reports',
    'build/qa/stage4/audit.json': '{"metrics":{"file":"stage4_assembled.vrm"}}',
    'build/qa/stage4/pbr_audit.json': '{"metrics":{"file":"stage4_assembled.glb"}}',
  };
  for (const [file, content] of Object.entries(files)) await put(file, content);
  const sha256 = Object.fromEntries(Object.entries(files).map(([p, data]) => [p, sha(data)]));
  const manifest = { active_stage: 4, snapshots: { 'stage-4': { path: 'state/snapshots/stage-4', sha256 } } };
  await put('state/pipeline_state.json', manifest);
  const live = async () => (await state()).versions.find(v => v.detailed);
  const before = await live();
  assert.equal(before.quality, 'verified');
  await put('build/stage4_accessory.glb', 'unrelated update');
  assert.equal((await live()).quality, 'verified');
  await put('build/stage4_assembled.glb', 'pbr changed');
  const changed = await live();
  assert.equal(changed.models[0].rev, before.models[0].rev);
  assert.equal(changed.quality, 'stale');
  await put('build/stage4_assembled.glb', 'pbr');
  assert.equal((await live()).quality, 'verified');
  delete sha256['build/stage4_assembled.glb'];
  await put('state/pipeline_state.json', manifest);
  assert.notEqual((await live()).quality, 'verified');
});
