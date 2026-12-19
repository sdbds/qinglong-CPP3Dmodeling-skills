// Same arguments as navigation.mjs. Test the bundled UI at fixed viewports;
// no page reload, browser resize or programmatic viewer calls between checks.
import { strict as assert } from 'node:assert';
import { createRequire } from 'node:module';
import { edge } from './browser-path.mjs';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { startServer } from '../../skills/qinglong-cpp3dmodeling-skills/preview/preview_server.mjs';

const [project, modules, outArg, external] = process.argv.slice(2);
const { chromium } = createRequire(modules ? path.resolve(modules, '../package.json') : import.meta.url)('playwright-core');
const out = path.resolve(outArg);
await mkdir(out, { recursive: true });
const service = external ? { url: external, close() {} } : await startServer(project);
const errors = [];
let browser;

async function measure(page) {
  return page.locator('#canvasA').evaluate(async canvas => {
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const rect = canvas.getBoundingClientRect();
    const gl = canvas.getContext('webgl2'), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const pixels = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    let n = 0, sx = 0, sy = 0, xx = 0, yy = 0;
    for (let i = 0; i < w * h; i++) {
      if (pixels[i * 4 + 3] < 155) continue;
      const x = i % w, y = Math.floor(i / w);
      n++; sx += x; sy += y; xx += x * x; yy += y * y;
    }
    // Convert the silhouette's second moments to CSS coordinates. Raw WebGL
    // pixels alone can look correct even if CSS stretches the final picture.
    const stretch = (rect.width / w) / (rect.height / h);
    const shape = Math.sqrt((n * xx - sx ** 2) / (n * yy - sy ** 2)) * stretch;
    return { css: [rect.width, rect.height], buffer: [w, h], n, shape, stretch, error: gl.getError(),
      resizes: window.qaWindowResizes, title: document.querySelector('#qaTitle').textContent,
      step: document.querySelector('#step').textContent, time: document.querySelector('#seek').valueAsNumber };
  });
}

async function exercise(width, height) {
  const page = await browser.newPage({ locale:'zh-CN', viewport: { width, height } });
  page.setDefaultTimeout(10000);
  page.on('pageerror', e => errors.push(e.message));
  const click = selector => page.locator(selector).click();
  const pause = async () => {
    if (await page.locator('#play').getAttribute('title') === '暂停') await click('#play');
    await page.locator('#seek').press('Home');
  };
  const screenshot = id => page.screenshot({ path: path.join(out, 'qa-size-' + width + '-' + id + '.png') });
  try {
    await page.goto(service.url);
    await page.locator('#fileLabel:not(:empty)').waitFor({ timeout: 30000 });
    await click('#reset');
    await page.evaluate(() => {
      window.qaWindowResizes = 0;
      window.addEventListener('resize', () => window.qaWindowResizes++);
    });
    const reference = await measure(page);
    assert(reference.n > 1000 && reference.error === 0);
    const check = async (id, isBody = true) => {
      if (isBody) {
        await page.locator('#evidence').waitFor({ state: 'hidden' });
      } else {
        await page.locator('#evidence .picture img, #evidence .picture canvas').first().waitFor();
      }
      const m = await measure(page);
      const label = width + ' ' + id;
      assert.equal(m.resizes, 0, label + ' unexpectedly resized window');
      if (isBody) {
        assert.equal(m.title, '身体相似度');
        assert.match(m.step, /全身旋转/);
        assert.equal(m.time, 0);
      }
      const drift = m.shape / reference.shape - 1;
      console.log(label, m.css.join('x'), 'buffer', m.buffer.join('x'), 'scale', m.stretch.toFixed(4),
        isBody ? 'shape drift ' + (100 * drift).toFixed(2) + '%' : 'image');
      if (m.error || m.n < 1000 || Math.abs(m.stretch - 1) > .005 || (isBody && Math.abs(drift) > .015)) {
        errors.push(label + ': ' + JSON.stringify(m));
      }
      if (id === 'nextItem' || id === 'prevItem') await screenshot(id);
    };
    await click('button[data-tab=qa]');
    await click('#qaList');
    await page.locator('#dialog .checkRow').filter({ hasText: '面部相似度' }).click();
    await pause();
    await click('#nextItem');
    await check('nextItem');
    await click('#nextItem');
    await click('#prevItem');
    await check('prevItem');
    await click('#next');
    await check('image', false);
    await click('#prev');
    await check('backFromImage');
    await click('#prev');
    await check('prevAcrossItem', false);
    await click('#next');
    await check('nextAcrossItem');
    await click('#prevItem');
    await click('#play');
    await click('#nextItem');
    await pause();
    await check('playing');
  } catch (e) {
    errors.push(width + ': ' + e.message);
    await screenshot('unexpected');
  } finally { await page.close(); }
}

try {
  browser = await chromium.launch({ executablePath: edge, headless: true,
    args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--disable-background-networking', '--disable-component-update'] });
  await exercise(752, 888);
  await exercise(1440, 900);
  assert.deepEqual(errors, []);
} finally {
  await browser?.close();
  await service.close();
}
