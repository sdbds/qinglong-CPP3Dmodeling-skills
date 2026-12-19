// Development-only. Same arguments as browser.mjs: project, modules, screenshots, optional running URL.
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
const failures = [];
let browser, page;

async function timeline(stage) {
  const read = async file => {
    const response = await fetch(new URL(file, service.url));
    assert.ok(response.ok, file);
    return response.json();
  };
  const id = 'live-' + stage;
  const v = (await read('/api/state?version=' + id)).versions.find(x => x.detailed);
  assert.equal(v.id, id);
  const reports = await Promise.all(v.reports.map(async f => ({...f, data:await read(f.url)})));
  const {items} = buildQA(v, reports);
  const steps = items.flatMap((item, index) => {
    let ms = 0;
    const total = item.steps.reduce((a, s) => a + Math.round(1000 * s.duration), 0);
    return item.steps.map((s, i) => {
      const step = {index, i, title:item.title, label:s.label, count:item.steps.length, at:ms/1000, total:total/1000};
      ms += Math.round(s.duration * 1000);
      return step;
    });
  });
  assert.ok(items.length > 2 && steps.length > items.length && steps.some(s => s.count === 1));
  console.log('Stage', stage, items.length, 'checks,', steps.length, 'steps');
  return {items, steps};
}

async function position(expected, paused = true) {
  const actual = await page.evaluate(() => {
    const el = selector => document.querySelector(selector);
    return {
      title:el('#qaTitle').textContent, panel:el('#report h2')?.textContent,
      label:el('#step').textContent.replace(/\s+/g,' ').trim(),
      marked:[...document.querySelectorAll('.seq[aria-pressed=true]')].map(b=>Number(b.dataset.idx)),
      at:el('#seek').valueAsNumber, total:Number(el('#seek').max), paused:el('#play').title === '播放',
    };
  });
  const {title,label,i,count,at,total} = expected;
  const target = {title, panel:title, label:(i+1)+' / '+count+' '+label, marked:[i], at, total, paused};
  if (!paused) {
    assert.ok(actual.at >= at && actual.at < at + 2, 'playing step moved backwards');
    target.at = actual.at;
  }
  assert.deepEqual(actual, target);
}

const click = s => page.locator(s).click({timeout:8000});
async function selectItem(index) {
  await click('#qaList');
  await page.locator('#dialog .checkRow').nth(index).click();
  if (await page.locator('#play').getAttribute('title') === '暂停') await click('#play');
  await page.locator('#seek').press('Home');
}

async function check(stage, name, run) {
  try {
    await run();
    console.log('OK', stage, name);
  } catch (err) {
    failures.push('Stage ' + stage + ' ' + name);
    console.error(failures.at(-1), err.message);
    await page.screenshot({path:path.join(out, 'navigation-' + stage + '-' + name + '.png')});
  }
}

async function exercise(stage) {
  const {items, steps} = await timeline(stage);
  await click('button[data-tab=live]');
  await page.locator('#stages .stage').nth(stage-1).click();
  await page.waitForFunction(id=>document.querySelector('#version').value === id, 'live-' + stage);
  await click('button[data-tab=qa]');
  await check(stage, 'seek', async () => {
    const index = items.findIndex(i=>i.id === 'silhouette');
    const expected = steps.find(s=>s.index===index && s.i===5);
    assert.ok(expected);
    await selectItem(index);
    await page.locator('#seek').evaluate((input, at) => {
      input.value = at;
      input.dispatchEvent(new Event('input', {bubbles:true}));
    }, expected.at);
    await position(expected);
  });
  await check(stage, 'forward', async () => {
    await selectItem(0);
    await position(steps[0]);
    for (let i=1; i<=steps.length; i++) {
      await click('#next');
      await position(steps[i % steps.length]);
    }
  });
  await check(stage, 'back', async () => {
    await selectItem(0);
    for (let i=steps.length-1; i>=0; i--) {
      await click('#prev');
      await position(steps[i]);
    }
  });
  await check(stage, 'single', async () => {
    const index = steps.findIndex(s=>s.count===1);
    await selectItem(steps[index].index);
    await click('#next');
    await position(steps[(index+1) % steps.length]);
    await click('#prev');
    await position(steps[index]);
  });
  await check(stage, 'items', async () => {
    assert.equal(await page.locator('#prevItem, #nextItem').count(), 2);
    await selectItem(0);
    await click('#next');
    await click('#prevItem');
    await position(steps.find(s=>s.index===items.length-1));
    await click('#nextItem');
    await position(steps[0]);
    await click('#nextItem');
    await position(steps.find(s=>s.index===1));
    await click('#prev');
    await position(steps[steps[0].count-1]);
    await click('#play');
    await click('#next');
    await position(steps[steps[0].count], false);
  });
  await check(stage, 'rapid', async () => {
    await selectItem(0);
    const count = steps[0].count + 1;
    const rect = await page.locator('#next').boundingBox();
    for (let i=0; i<count; i++) await page.mouse.click(rect.x+rect.width/2, rect.y+rect.height/2);
    await position(steps[count]);
    // Allow deferred image decodes and at least one project refresh to finish.
    await page.waitForTimeout(1400);
    await position(steps[count]);
    await page.locator('.picture img').first().waitFor({state:'visible',timeout:5000});
    await page.screenshot({path:path.join(out, 'navigation-' + stage + '.png')});
    await click('#play');
    await click('#next');
    await page.waitForTimeout(120);
    await position(steps[count+1], false);
  });
}

try {
  browser = await chromium.launch({executablePath:edge,headless:true,
    args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-background-networking','--disable-component-update']});
  page = await browser.newPage({locale:'zh-CN',viewport:{width:1440,height:900}});
  page.on('pageerror', e=>failures.push(e.message));
  await page.goto(service.url);
  await page.locator('#fileLabel:not(:empty)').waitFor();
  for (const stage of [4,3]) await exercise(stage);
  assert.deepEqual(failures, []);
} finally {
  await browser?.close();
  await service.close();
}
