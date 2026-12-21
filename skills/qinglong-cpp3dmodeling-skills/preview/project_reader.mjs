import { createHash } from 'node:crypto';
import { open, readdir, realpath, stat } from 'node:fs/promises';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const models = /\.(vrm|glb)$/i;
const clip = /\.vrma$/i;
const image = /\.(png|jpe?g|webp)$/i;
const report = /^(?:(?:\w+_)?(?:audit|report|topology|preservation)|gate|geometry|check|gltf_validator|registration|measurements|viewer|anatomy|clearance|fittings|head_refit)\.json$/i;
const qaDirs = /^(?:(?:ortho_|depth_|source_)?(?:silhouette|face_likeness|body_likeness)|face_priors|hair_segments|segments|textures|masks|ortho|clay|strip|rig|expressions|motion|viewer|front|side|back|top|poses|frames)$/;
const angle = /^(?:head|body)_(?:front|left|right|back)\.(png|jpe?g|webp)$/i;
const sum = value => createHash('sha256').update(value).digest('hex');
const nameOf = p => path.posix.basename(p);
const stamp = s => [s.dev, s.ino, s.size, s.mtimeNs, s.ctimeNs].join('-');
const allowedStage = s => Number.isInteger(s) && s >= 1 && s <= 8;
const text = v => typeof v === 'string' ? v : '';
const relative = s => text(s).replaceAll('\\', '/');
const safe = s => s && !s.includes(':') && !s.includes('\0')
  && s.split('/').every(p => p && p !== '..' && p !== '.' && !/[. ]$/.test(p));

// Stage paths inside a candidate are logical project paths, not necessarily
// relative to the workspace root (e.g. build/head04/build/qa/stage4).
function stageBase(stage, keys, gate) {
  const suffix = 'build/qa/stage' + stage + '/gate.json';
  const source = gate || keys.find(k => k.endsWith(suffix)) ||
    keys.find(k => k.includes('build/stage' + stage + '_') && models.test(k));
  if (!source) return '';
  const at = source.lastIndexOf('build/');
  const prefix = source.slice(0, Math.max(at, 0));
  return !prefix || (prefix.startsWith('build/') && safe(prefix.slice(0, -1))) ? prefix : null;
}

function snapshotList(state) {
  const seen = new Set();
  const result = [];
  for (const [id, data] of Object.entries(state.snapshots ?? {})) {
    const stage = Number(/^stage-?([1-8])(?:-|$)/.exec(id)?.[1]);
    const file = relative(data?.path);
    if (!stage || !safe(file) || !file.startsWith('state/snapshots/') || seen.has(file)) continue;
    const hashes = data.sha256 && typeof data.sha256 === 'object'
      ? Object.fromEntries(Object.entries(data.sha256).map(([k, v]) => [relative(k), v])) : {};
    const single = models.test(file);
    if (single) hashes[nameOf(file)] = data.sha256;
    const keys = Object.keys(hashes);
    const base = stageBase(stage, keys);
    if (base === null) continue;
    const dir = (single ? path.posix.dirname(file) : file) + '/';
    result.push({ id, stage, dir, base, hashes, single: single ? nameOf(file) : null });
    seen.add(file);
  }
  return result;
}

function rank(name) {
  return (/(?:assembled|rigged|expressive|release|landmarks|^model)\./i.test(name) ? 0 : 2)
    + (/\.vrm$/i.test(name) ? 0 : 1);
}

export async function createProjectReader(project) {
  const root = await realpath(project);
  if (!(await stat(root)).isDirectory()) throw new Error('Expected a project directory');
  const registry = new Map();
  const previous = new Map();
  const missingSince = new Map();
  const hashes = new Map();
  const activeReads = new Set();
  let stateCache;
  let stateMissingSince = 0;

  function isPinned(url) {
    for (const set of activeReads) if (set.has(url)) return true;
    return false;
  }

  function pruneRegistry() {
    if (registry.size <= 4096) return;
    for (const key of registry.keys()) {
      if (registry.size <= 4096) break;
      if (!isPinned(key)) registry.delete(key);
    }
  }

  // Never resolve user-supplied HTTP paths. Only issue IDs for discovered
  // assets; check the real file again when serving it, including junctions.
  async function resolveFile(logical) {
    if (!safe(logical)) return;
    const file = path.join(root, logical);
    const real = await realpath(file).catch(() => null);
    if (real && !path.relative(file, real)) return file;
  }

  async function list(logical) {
    const dir = await resolveFile(logical);
    if (!dir) return [];
    return (await readdir(dir, { withFileTypes: true }).catch(() => []))
      .sort((a,b) => a.name.localeCompare(b.name, 'en'));
  }

  async function metadata(logical) {
    const file = await resolveFile(logical);
    if (!file) return;
    const info = await stat(file, { bigint: true }).catch(() => null);
    if (!info?.isFile()) return;
    return { logical, bytes: Number(info.size), mtime: Number(info.mtimeMs), stamp: stamp(info) };
  }

  async function checkedOpen(item) {
    const file = await resolveFile(item.logical);
    if (!file) throw new Error('Not available');
    const fh = await open(file, 'r');
    try {
      if (stamp(await fh.stat({ bigint: true })) !== item.stamp || !await resolveFile(item.logical))
        throw new Error('File changed');
      return fh;
    } catch (error) {
      await fh.close();
      throw error;
    }
  }

  async function readState() {
    const item = await metadata('state/pipeline_state.json');
    if (!item) {
      if (stateCache) {
        if (!stateMissingSince) stateMissingSince = Date.now();
        if (Date.now() - stateMissingSince < 2000) throw new Error('Waiting for state replacement');
        stateCache = null;
        stateMissingSince = 0;
      }
      return {};
    }
    stateMissingSince = 0;
    if (stateCache?.stamp === item.stamp) return stateCache.value;
    if (!item.bytes || item.bytes > 64 * 1024 * 1024) throw new Error('Invalid pipeline state');
    const fh = await checkedOpen(item);
    try {
      const value = JSON.parse((await fh.readFile('utf8')).replace(/^\uFEFF/, ''));
      if (!value || Array.isArray(value) || typeof value !== 'object') throw new Error('Invalid pipeline state');
      stateCache = { value, stamp: item.stamp };
      return value;
    } finally {
      await fh.close();
    }
  }

  async function asset(dir, logical, pinned) {
    const item = await metadata(dir + logical);
    if (!item || !item.bytes) return;
    const rev = sum(item.logical + ':' + item.stamp).slice(0, 24);
    const url = '/asset/' + rev + path.posix.extname(logical).toLowerCase();
    registry.delete(url);
    registry.set(url, item);
    pinned?.add(url);
    pruneRegistry();
    return { name: nameOf(logical), path: logical, url, rev, bytes: item.bytes };
  }

  async function fingerprint(entry) {
    const record = registry.get(entry.url);
    if (!record) throw new Error('Asset record evicted');
    const cached = hashes.get(record.logical);
    if (cached?.stamp === record.stamp) return cached;
    const hash = createHash('sha256');
    const result = { stamp: record.stamp };
    const fh = await checkedOpen(record);
    try {
      const isReport = report.test(entry.name);
      if (isReport && entry.bytes <= 16 * 1024 * 1024) {
        const bytes = await fh.readFile();
        hash.update(bytes);
        try {
          const data = JSON.parse(bytes.toString('utf8').replace(/^\uFEFF/, ''));
          result.target = nameOf(relative(data?.metrics?.file));
          if (entry.name==='face_priors_report.json') result.expected = data?.metrics?.sha256;
        } catch {
          result.invalid = true;
        }
      } else {
        if (isReport) result.invalid = true;
        for await (const chunk of fh.createReadStream({ autoClose: false })) hash.update(chunk);
      }
      if (stamp(await fh.stat({ bigint: true })) !== record.stamp) throw new Error('Changed while hashing');
    } finally {
      await fh.close();
    }
    result.hash = hash.digest('hex');
    hashes.set(record.logical, result);
    return result;
  }

  async function quality(version, expected) {
    const model = version.models[0];
    const { reports, images } = version;
    const evidence = new Set(model ? [model, ...reports, ...images] : [...reports, ...images]);
    let complete = Boolean(model || version.stage <= 2);
    const last = previous.get(version.id);
    const bindings = new Map();
    let stale = false;
    for (const r of reports) {
      const info = await fingerprint(r);
      if (info.invalid) complete = false;
      // metrics.file may name the paired PBR export or a separate body/head.
      // Match only in this version's inventory, never open a path from JSON.
      let subject = model;
      if (info.target) {
        const matches = version.models.filter(f => f.name.toLowerCase() === info.target.toLowerCase());
        subject = matches.length === 1 ? matches[0] : null;
        if (subject) evidence.add(subject);
        else complete = false;
        if (info.expected && (!subject || (await fingerprint(subject)).hash!==info.expected)) return 'stale';
      }
      const binding = [model?.rev, subject?.rev].join('/');
      const observed = last?.bindings.get(r.rev) ?? binding;
      const reportRecord = registry.get(r.url);
      const subjectRecord = subject && registry.get(subject.url);
      if (observed !== binding || (reportRecord && subjectRecord &&
          reportRecord.mtime + 1000 < subjectRecord.mtime)) stale = true;
      bindings.set(r.rev, observed);
    }
    previous.set(version.id, { path: model?.path, candidate: version.candidate, bindings });
    if (!reports.length && !images.some(f => !f.ref)) return 'unverified';
    // File times may disprove freshness, never establish an identity.
    for (const entry of evidence) {
      const wanted = text(expected[entry.path]).toLowerCase();
      if (!/^[a-f0-9]{64}$/.test(wanted)) complete = false;
      else if ((await fingerprint(entry)).hash !== wanted) return 'stale';
    }
    if (complete) return 'verified';
    return stale ? 'stale' : 'unverified';
  }

  async function details(v, source, state, pinned) {
    const { dir, base } = source;
    const entries = [];
    async function walk(folder, depth = 0) {
      for (const d of await list(dir + folder)) {
        const key = folder + '/' + d.name;
        if (d.isDirectory() && depth < 3 && qaDirs.test(d.name)) await walk(key, depth + 1);
        if (d.isFile() && (report.test(d.name) || image.test(d.name) || clip.test(d.name))) entries.push(key);
      }
    }
    if (v.kind !== 'output') {
      const qa = base + 'build/qa/stage' + v.stage;
      await walk(qa);
      if (!entries.length && v.kind === 'snapshot') {
        if (source.id === 'stage-2-depth') await walk('build/qa/stage2-depth');
        else await walk('qa');
      }
      if (v.stage >= 7) {
        for (const folder of ['input', 'build', 'motions', 'animations']) {
          for (const d of await list(dir + base + folder)) {
            if (d.isFile() && clip.test(d.name)) entries.push(base + folder + '/' + d.name);
          }
        }
      }
      const masks = state['stage' + v.stage]?.referenceMasks ?? {};
      const refs = { default: relative(state.qaViews), face: relative(masks.face), silhouette: relative(masks.silhouette) };
      for (const [refType, folder] of Object.entries(refs)) {
        const dirs = [];
        const prefix = base + folder + '/';
        if (safe(folder) && folder.startsWith('views/') && (v.stage >= 3
            || Object.keys(source.hashes).some(k => k.startsWith(prefix)))) dirs.push(folder);
        if (refType === 'default') {
          // A snapshot may predate the project's currently selected QA views.
          if (v.kind === 'snapshot' && v.stage >= 3 &&
              Object.keys(source.hashes).some(k => k.startsWith(base + 'views/registered/'))) {
            dirs.push('views/registered');
          }
          dirs.push('views');
        }
        for (const folder of dirs) {
          const files = (await list(dir + base + folder)).filter(d => d.isFile() && angle.test(d.name));
          if (!files.length) continue;
          for (const d of files) {
            const file = await asset(dir, base + folder + '/' + d.name, pinned);
            if (file) v.images.push({ ...file, ref: true, refType });
          }
          break;
        }
      }
    }
    const model = v.models[0];
    const indexed = model && Object.hasOwn(source.hashes, model.path);
    for (const key of entries) {
      const f = await asset(dir, key, pinned);
      if (!f) continue;
      // Live stage directories can retain earlier experiments outside the
      // selected snapshot. Never let those older files replace its reports.
      const fRecord = registry.get(f.url);
      const modelRecord = model && registry.get(model.url);
      if (indexed && !Object.hasOwn(source.hashes, key) && !clip.test(key)
          && fRecord && modelRecord && fRecord.mtime < modelRecord.mtime) continue;
      if (report.test(f.name)) v.reports.push(f);
      else if (clip.test(key)) v.clips.push(f);
      else v.images.push(f);
    }
    v.quality = await quality(v, source.hashes);
    v.rev = sum(JSON.stringify(v)).slice(0, 24);
    v.detailed = true;
  }

  async function read(selection) {
    const pinned = new Set();
    activeReads.add(pinned);
    try {
      const state = await readState();
      const stage = Number(state.activeStage ?? state.active_stage);
      const approved = state.approvedStages ?? state.approved_stages ?? [];
      const versions = [];
      const sources = new Map();
      const snapshots = snapshotList(state);
      if (!snapshots.length) {
        for (const d of await list('state/snapshots')) {
          const n = Number(/^stage-([1-8])$/.exec(d.name)?.[1]);
          if (n && d.isDirectory()) snapshots.push({
            id: d.name, stage: n, dir: 'state/snapshots/' + d.name + '/', base: '', hashes: {},
          });
        }
      }
      const folders = new Map();
      async function files(folder) {
        if (!folders.has(folder)) folders.set(folder, await list(folder));
        return folders.get(folder);
      }
      async function add(id, label, n, kind, candidate, source, keys, show, isApproved) {
        const items = [];
        for (const key of keys) {
          const file = await asset(source.dir, key, pinned);
          if (file) items.push(file);
        }
        const last = previous.get(id);
        const prior = last?.candidate === candidate && last?.path;
        if (kind === 'live' && prior && !items.some(f => f.path === prior)) {
          if (!missingSince.has(id)) missingSince.set(id, Date.now());
          if (Date.now() - missingSince.get(id) < 2000) throw new Error('Waiting for model replacement');
        } else missingSince.delete(id);
        if (!items.length && !show) return;
        items.sort((a,b) => rank(a.name) - rank(b.name));
        sources.set(id, source);
        versions.push({ id, label, stage: n, kind, candidate, models: items, approved: isApproved || null,
          images: [], reports: [], clips: [], quality: 'unverified' });
      }

      for (let n = 1; n <= 8; n++) {
        const info = state['stage' + n] ?? {};
        const candidate = text(info.candidate);
        const ref = snapshots.find(s => s.id === (candidate || 'stage-' + n));
        const gate = relative(info.gate);
        const base = gate ? stageBase(n, [], gate) : ref?.base ?? '';
        const conflict = candidate && ref && gate && ref.base !== base
          && Object.hasOwn(ref.hashes, ref.base + 'build/qa/stage' + n + '/gate.json');
        if (base === null || (gate && (!safe(gate) || !gate.startsWith('build/'))) || conflict) {
          if (stage === n || selection === 'live-' + n) throw new Error('Waiting for consistent stage paths');
          continue;
        }
        const build = base + 'build';
        const names = await files(build);
        const keys = names.filter(d => d.isFile() && models.test(d.name)
          && new RegExp('^stage' + n + '[_.-]', 'i').test(d.name)).map(d => build + '/' + d.name);
        const show = stage === n || (await files(build + '/qa')).some(d => d.isDirectory() && d.name === 'stage' + n);
        await add('live-' + n, 'Stage ' + n, n, 'live', candidate,
          { dir: '', base, hashes: ref?.hashes ?? {} }, keys, show, Array.isArray(approved) && approved.includes(n));
      }

      for (const snap of snapshots) {
        const { id, stage: n, base, dir } = snap;
        const keys = snap.single ? [snap.single] : Object.keys(snap.hashes).filter(k =>
          safe(k) && models.test(k) && (k.startsWith(base + 'build/stage' + n + '_') || k === 'model.vrm'));
        if (!keys.length) {
          for (const d of await files(dir.slice(0, -1))) {
            if (d.isFile() && models.test(d.name)) keys.push(d.name);
          }
          for (const d of await files(dir + base + 'build')) {
            if (d.isFile() && d.name.startsWith('stage' + n + '_') && models.test(d.name))
              keys.push(base + 'build/' + d.name);
          }
        }
        const ok = Array.isArray(approved) && approved.includes(n)
          && (state.approvals?.['stage-' + n]?.candidate === id || id === 'stage-' + n
            || relative(state.snapshots?.['stage-' + n]?.path) === dir.slice(0, -1));
        await add('snapshot-' + id, id, n, 'snapshot', id, snap, keys, n < 3, ok);
      }

      const canonical = state.canonical_outputs ?? state.canonicalOutputs ?? {};
      const outputHashes = {};
      for (const v of Object.values(canonical)) {
        const p = relative(v?.path);
        if (safe(p) && /^output\/[^/]+\.(vrm|glb)$/i.test(p)) outputHashes[p] = v.sha256;
      }
      const delivered = Object.keys(outputHashes);
      if (!delivered.length) {
        for (const d of await files('output')) if (d.isFile() && models.test(d.name)) delivered.push('output/' + d.name);
      }
      await add('output', 'Output', 7, 'output', '', { dir: '', base: '', hashes: outputHashes }, delivered);
      const active = versions.find(v => v.stage === stage && v.kind === 'live')
        ?? versions.filter(v => v.kind === 'live' && v.models.length).at(-1)
        ?? versions.find(v => v.kind === 'output') ?? versions.at(-1);
      const selected = versions.find(v => v.id === selection) ?? active;
      if (selected) {
        const latest = selected.models[0];
        const record = latest && registry.get(latest.url);
        if (record && Date.now() - record.mtime < 250) {
          await delay(250);
          if ((await metadata(record.logical))?.stamp !== record.stamp) throw new Error('Updating model');
        }
        await details(selected, sources.get(selected.id), state, pinned);
      }
      return { project: text(state.character_name ?? state.characterName) || path.basename(root),
        activeId: active?.id ?? null, versions };
    } finally {
      activeReads.delete(pinned);
      pruneRegistry();
    }
  }

  async function openAsset(url) {
    const item = registry.get(url);
    if (!item) return;
    return { fh: await checkedOpen(item), bytes: item.bytes };
  }

  return { read, openAsset };
}
