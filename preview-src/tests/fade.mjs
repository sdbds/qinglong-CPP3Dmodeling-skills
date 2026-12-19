// Development-only. Same arguments as navigation.mjs: project, modules, screenshots, optional running URL.
import { strict as assert } from 'node:assert';
import { createRequire } from 'node:module';
import { edge } from './browser-path.mjs';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { startServer } from '../../skills/qinglong-cpp3dmodeling-skills/preview/preview_server.mjs';
import { buildQA } from '../qa_reader.mjs';

const [project, modules, outArg, external] = process.argv.slice(2);
const { chromium } = createRequire(modules ? path.resolve(modules, '../package.json') : import.meta.url)('playwright-core');
const out = path.resolve(outArg);
await mkdir(out, {recursive:true});
const service = external ? {url:external, close() {}} : await startServer(project);
let browser;

async function read(file) {
  const res = await fetch(new URL(file, service.url));
  assert.ok(res.ok, file);
  return res.json();
}

function inspectPicture(picture) {
  const box = node => {
    const {x,y,width,height} = node.getBoundingClientRect();
    return [x,y,width,height];
  };
  const layers = [...picture.querySelectorAll('.wipeLayer')];
  const overlay = getComputedStyle(layers[1]);
  const marker = picture.querySelector('.wipeMarker');
  const hasLine = marker && marker.getBoundingClientRect().width > 0
    && getComputedStyle(marker).visibility === 'visible' && Number(getComputedStyle(marker).opacity) > 0;
  return {
    geometry: [box(picture), ...layers.flatMap(layer => [box(layer), box(layer.querySelector('img'))])],
    opacity: Number(overlay.opacity), clip: overlay.clipPath,
    line: hasLine ? marker.getBoundingClientRect().x : null,
    fraction: picture.querySelector('input')?.valueAsNumber,
  };
}

try {
  const state = await read('/api/state?version=live-4');
  const version = state.versions.find(v => v.detailed);
  assert.equal(version?.id, 'live-4', 'Stage 4 live data required');
  const reports = await Promise.all(version.reports.map(async f => ({...f, data:await read(f.url)})));
  const item = buildQA(version, reports).items.find(i => i.id === 'silhouette');
  const index = item?.steps.findIndex((s, i, all) => s.kind === 'comparison'
    && all[i+1]?.kind === 'image' && all[i+1].view === s.view);
  assert.ok(index >= 0, 'No comparison with a matching measured silhouette difference');
  const start = item.steps.slice(0,index).reduce((ms,s) => ms + Math.round(s.duration * 1000), 0);
  const step = item.steps[index];
  const diff = item.steps[index+1];

  browser = await chromium.launch({executablePath:edge,headless:true,
    args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-background-networking','--disable-component-update']});
  const page = await browser.newPage({locale:'zh-CN',viewport:{width:1440,height:900}});
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  const snap = name => page.screenshot({path:path.join(out,'fade-'+name+'.png')});
  await page.goto(service.url);
  await page.locator('#fileLabel:not(:empty)').waitFor();
  await page.locator('#stages .stage').nth(version.stage-1).click();
  await page.waitForFunction(id => document.querySelector('#version').value === id, version.id);
  await page.locator('.checkRow').filter({has:page.getByText(item.title,{exact:true})}).click();
  const play = page.locator('#play');
  if (await play.getAttribute('title') === '暂停') await play.click();
  async function checkStep(i) {
    assert.equal(await play.getAttribute('title'), '播放');
    assert.equal(await page.locator('#qaTitle').textContent(), item.title);
    assert.equal(await page.locator('.seq[aria-pressed=true]').getAttribute('data-idx'), String(i));
    assert.equal(await page.locator('#typeLabel').getAttribute('data-kind'), item.steps[i].kind);
  }
  const picture = page.locator('#evidence .picture');
  let geometry;
  for (const [fraction, expected] of [[0,0],[0.5,0.5],[0.85,1]]) {
    const position = (start + Math.round(fraction * step.duration * 1000)) / 1000;
    await page.locator('#seek').evaluate((input, seconds) => {
      input.value = seconds;
      input.dispatchEvent(new Event('input', {bubbles:true}));
    }, position);
    await checkStep(index);
    await picture.locator('.wipeLayer img').nth(1).waitFor({state:'attached'});
    const result = await picture.evaluate(inspectPicture);
    geometry ??= result.geometry;
    assert.equal(geometry.length, 5);
    assert.ok(geometry.every(([, ,w,h]) => w > 0 && h > 0));
    assert.deepEqual(result.geometry, geometry, 'Fade should not move or scale either image');
    assert.equal(result.line, null, 'Default comparison should have no visible vertical divider');
    assert.equal(result.clip, 'none');
    assert.ok(Math.abs(result.opacity - expected) < 0.03, 'Unexpected opacity ' + result.opacity);
    console.log('fade', fraction, result.opacity);
    await snap(String(fraction * 100));
  }

  await page.locator('#wipeMode').click();
  await checkStep(index);
  const slider = picture.locator('input[type=range]');
  await slider.waitFor({state:'visible'});
  const rect = await slider.boundingBox();
  await page.mouse.move(rect.x+rect.width*0.25, rect.y+rect.height/2);
  await page.mouse.down();
  const left = await picture.evaluate(inspectPicture);
  await page.mouse.move(rect.x+rect.width*0.75, rect.y+rect.height/2, {steps:10});
  await page.mouse.up();
  const right = await picture.evaluate(inspectPicture);
  assert.ok(left.line !== null && right.line - left.line > rect.width*0.35);
  assert.ok(right.fraction > left.fraction);
  assert.notEqual(left.clip, right.clip);
  await checkStep(index);
  await snap('manual');
  await page.locator('#fadeMode').click();
  await checkStep(index);
  const restored = await picture.evaluate(inspectPicture);
  assert.equal(restored.line, null);
  assert.equal(restored.clip, 'none');
  assert.deepEqual(restored.geometry, geometry);
  await page.locator('#next').click();
  await checkStep(index+1);
  const evidence = picture.locator(':scope > img');
  await evidence.waitFor({state:'visible'});
  assert.equal(await evidence.evaluate(img => img.currentSrc), new URL(diff.url,service.url).href);
  assert.deepEqual(errors, []);
  await snap('difference');
  console.log('Manual wipe, return to fade and measured difference OK:', diff.asset);
} finally {
  await browser?.close();
  await service.close();
}
