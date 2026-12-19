// Development check, no server or files written. Pass a still full-body avatar and a head-only GLB.
// node tests/resize.mjs <body.vrm> <head.glb> [node_modules]
import { strict as assert } from 'node:assert';
import { edge } from './browser-path.mjs';
import { createRequire } from 'node:module';
import path from 'node:path';

const [body, head, modules = path.resolve(import.meta.dirname, '../node_modules')] = process.argv.slice(2);
assert(body && head, 'Pass full body and head-only model paths');
const require = createRequire(path.resolve(modules, '../package.json'));
const { outputFiles } = await require('esbuild').build({
  entryPoints: [path.resolve(import.meta.dirname, '../renderer.mjs')],
  write: false, bundle: true, format: 'iife', globalName: 'Preview', nodePaths: [path.resolve(modules)],
});
const browser = await require('playwright-core').chromium.launch({
  executablePath: edge,
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-background-networking'],
});
try {
  const root = 'http://127.0.0.1:9335/';
  const page = await browser.newPage({ viewport: { width: 1040, height: 850 }, deviceScaleFactor: 1.25 });
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  await page.route('**/*', route => {
    const url = route.request().url();
    if (url === root) return route.fulfill({ contentType: 'text/html', body: '<canvas style="display:block"></canvas>' });
    if (url === root + 'body') return route.fulfill({ path: path.resolve(body) });
    if (url === root + 'face') return route.fulfill({ path: path.resolve(head) });
    return route.abort();
  });
  await page.goto(root);
  await page.addScriptTag({ content: outputFiles[0].text });
  const cases = [
    ['desktop', 945, 796, 5, 59],
    ['narrow', 462, 696, 5, 59],
    ['split', 334.5, 800, 69, 59],
    ['wipe', 670, 800, 69, 59],
    ['qa', 670, 580, 23, 0],
    ['mobile', 390, 615, 5, 59],
    ['mobileSplit', 193, 626, 69, 59],
    ['short', 998, 253, 69, 59],
    ['noInset', 998, 253, 0, 0],
    ['restore', 945, 796, 5, 59],
  ];
  await page.evaluate(async () => {
    window.canvas = document.querySelector('canvas');
    window.viewer = await Preview.createViewer(canvas);
  });
  for (const shot of ['body', 'face']) {
    await page.evaluate(async name => {
      await viewer.load('/' + name);
      viewer.frame(name);
    }, shot);
    const metrics = [];
    for (const [id, width, height, top, bottom] of cases) {
      const m = await page.evaluate(async row => {
        const [id, width, height, top, bottom, shot] = row;
        canvas.style.width = width + 'px';
        canvas.style.height = height + 'px';
        canvas.dataset.insets = top + ',' + bottom;
        if (id === 'qa') viewer.demo('light', .4, { shot });
        if (id === 'mobile') viewer.demo(null);
        // Exercise the observer alone as well as the application's explicit resize.
        if (id !== 'narrow') viewer.resize();
        await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(r))));
        const gl = canvas.getContext('webgl2'), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
        const pixels = new Uint8Array(w * h * 4);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        let n = 0, x1 = w, x2 = -1, y1 = h, y2 = -1, sx = 0, sy = 0, xx = 0, yy = 0;
        for (let i = 0; i < w * h; i++) {
          if (pixels[i * 4 + 3] < 155) continue;
          const x = i % w, y = h - 1 - Math.floor(i / w);
          x1 = Math.min(x1, x); x2 = Math.max(x2, x);
          y1 = Math.min(y1, y); y2 = Math.max(y2, y);
          sx += x; sy += y; xx += x * x; yy += y * y; n++;
        }
        // The projected silhouette's second moments ignore stray 1px hairs at the edge.
        const ratio = Math.sqrt((n * xx - sx ** 2) / (n * yy - sy ** 2)) * (width / w) / (height / h);
        const { position, target } = viewer.getCamera();
        const distance = Math.hypot(...position.map((p, i) => p - target[i]));
        return { ratio, distance, n, error: gl.getError(), x1, x2, w, y1: y1 * height / h, y2: (y2 + 1) * height / h };
      }, [id, width, height, top, bottom, shot]);
      console.log(shot, id, 'silhouette', m.ratio.toFixed(5), 'camera', m.distance.toFixed(4));
      assert.equal(m.error, 0);
      assert(m.n > 500, 'Nonblank model');
      assert(m.x1 > 0 && m.x2 < m.w - 1 && m.y1 >= top - 1 && m.y2 <= height - bottom + 1,
        'Clipped ' + shot + ' in ' + id);
      metrics.push(m);
    }
    assert(metrics.every(m => Math.abs(m.distance - metrics[0].distance) < 1e-6), 'Camera moved on resize');
    assert(metrics.every(m => Math.abs(m.ratio / metrics[0].ratio - 1) < .01), 'Aspect drift > 1%');
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
