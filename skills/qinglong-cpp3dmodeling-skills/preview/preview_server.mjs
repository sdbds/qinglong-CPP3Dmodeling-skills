import { spawn } from 'node:child_process';
import { realpathSync } from 'node:fs';
import { open } from 'node:fs/promises';
import { createServer } from 'node:http';
import path from 'node:path';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { createProjectReader } from './project_reader.mjs';

const staticRoutes = new Map([
  ['/', 'preview.html'], ['/preview.html', 'preview.html'], ['/dist/app.js', 'dist/app.js'],
  ['/style.css', 'style.css'], ['/favicon.svg', 'favicon.svg'],
]);
const types = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8', '.json': 'application/json; charset=utf-8',
  '.png': 'image/png', '.webp': 'image/webp', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml', '.glb': 'model/gltf-binary', '.vrm': 'model/gltf-binary',
  '.vrma': 'model/gltf-binary',
};

function fail(res, code) {
  res.writeHead(code, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end(code === 503 ? 'Project files are updating' : 'Unavailable');
}

async function sendFile(req, res, fh, bytes, name) {
  try {
    res.writeHead(200, {
      'Content-Type': types[path.extname(name).toLowerCase()] ?? 'application/octet-stream',
      'Content-Length': bytes,
    });
    if (req.method === 'HEAD') return res.end();
    await pipeline(fh.createReadStream({ autoClose: false }), res);
  } finally {
    await fh.close();
  }
}

export async function startServer(project, { port = 0 } = {}) {
  if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error('Invalid preview port');
  const reader = await createProjectReader(project);
  const host = '127.0.0.1';
  let authority = '';
  let origin = '';
  const server = createServer(async (req, res) => {
    if (!authority) return fail(res, 503);
    const site = req.headers['sec-fetch-site'];
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Content-Security-Policy',
      "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; " +
      "connect-src 'self' blob: data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'");
    if (req.headers.host !== authority || (req.headers.origin && req.headers.origin !== origin)
        || (site && site !== 'none' && site !== 'same-origin')) return fail(res, 403);
    if (req.method !== 'GET' && req.method !== 'HEAD') return fail(res, 405);
    try {
      const { pathname, searchParams } = new URL(req.url, origin);
      if (pathname === '/api/state') {
        const state = await reader.read(searchParams.get('version'));
        res.writeHead(200, { 'Content-Type': types['.json'] });
        return res.end(JSON.stringify(state));
      }
      const name = staticRoutes.get(pathname);
      if (name) {
        const fh = await open(new URL(name, import.meta.url), 'r');
        let bytes;
        try {
          bytes = (await fh.stat()).size;
        } catch (error) {
          await fh.close();
          throw error;
        }
        return await sendFile(req, res, fh, bytes, name);
      }
      if (pathname.startsWith('/asset/')) {
        const file = await reader.openAsset(pathname);
        if (file) return await sendFile(req, res, file.fh, file.bytes, pathname);
      }
      fail(res, 404);
    } catch {
      if (res.headersSent || res.destroyed) res.destroy();
      else fail(res, req.url.startsWith('/api/state') ? 503 : 404);
    }
  });

  await new Promise((resolve, reject) => {
    function onError(err) {
      if (port && err.code === 'EADDRINUSE') {
        port = 0;
        server.listen(port, host);
      } else reject(err);
    }
    server.on('error', onError);
    server.once('listening', () => {
      server.off('error', onError);
      authority = host + ':' + server.address().port;
      origin = 'http://' + authority;
      resolve();
    });
    server.listen(port, host);
  });
  const url = origin + '/';
  return { server, url, close: () => new Promise(resolve => {
    server.close(resolve);
    server.closeAllConnections();
  }) };
}

export async function main(args) {
  const usage = 'node preview_server.mjs <project> [--port 0] [--open]';
  let project, port = 0, launch = false;
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--open') launch = true;
    else if (arg === '--port') {
      const rawPort = args[++i];
      if (!rawPort || !rawPort.trim()) throw new Error('Invalid preview port');
      port = Number(rawPort);
    }
    else if (arg === '--help') return console.log(usage);
    else if (!project && !arg.startsWith('-')) project = arg;
    else throw new Error(usage);
  }
  if (!project) throw new Error(usage);
  const { url } = await startServer(project, { port });
  console.log('Preview: ' + url + '\nCtrl+C to stop.');
  if (launch) {
    const win = process.platform === 'win32';
    const winRoot = process.env.SystemRoot || process.env.WINDIR;
    if (win && !winRoot) {
      console.warn('Please open ' + url + ' in your browser.');
    } else {
      const launcher = win ? path.join(winRoot, 'System32', 'rundll32.exe')
        : process.platform === 'darwin' ? 'open' : 'xdg-open';
      const browser = spawn(launcher, win ? ['url.dll,FileProtocolHandler', url] : [url], {
        windowsHide: true, detached: true, stdio: 'ignore',
      });
      browser.on('error', () => console.warn('Please open ' + url + ' in your browser.'));
      browser.unref();
    }
  }
}

// The installed skill may be reached through a Windows directory junction.
function isEntrypoint() {
  if (!process.argv[1]) return false;
  try {
    return realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url));
  } catch { return false; }
}

if (isEntrypoint()) {
  main(process.argv.slice(2)).catch(error => {
    console.error(error.code || error.message);
    process.exitCode = 1;
  });
}
