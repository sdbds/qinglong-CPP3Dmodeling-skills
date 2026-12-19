// Compile once for distribution. The project being reviewed is never a dependency source.
import { createRequire } from 'node:module';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';

const root = import.meta.dirname;
const modules = path.resolve(process.argv[2] || path.join(root, 'node_modules'));
const require = createRequire(path.join(modules, '..', 'package.json'));
const { build } = require('esbuild');
const out = path.resolve(root,'../skills/qinglong-cpp3dmodeling-skills/preview/dist');
await mkdir(out, {recursive:true});
const built = await build({
  absWorkingDir: root,
  entryPoints: ['app.mjs'], platform: 'browser', format:'iife', target:'es2022',
  minify:true, write:false, bundle:true, metafile:true, legalComments:'inline',
  nodePaths:[modules], outfile:'dist/app.js',
});
const licenses = new Set();
for (const input of Object.keys(built.metafile.inputs)) {
  const pkg = input.replaceAll('\\','/').split('node_modules/')[1]?.match(/^(?:@[^/]+\/)?[^/]+/)?.[0];
  if (pkg) licenses.add(pkg);
}
const notices=[];
for (const pkg of licenses) {
  let notice;
  for (const name of ['LICENSE','LICENSE.md','LICENSE.txt']) {
    try { notice = await readFile(path.join(modules,pkg,name),'utf8'); break; }
    catch(e) { if (e.code !== 'ENOENT') throw e; }
  }
  if (!notice) throw new Error('No license for ' + pkg);
  notices.push(pkg + '\n' + notice.trim());
}
await writeFile(path.join(out,'app.js'), '/*!\n' + notices.join('\n\n').replaceAll('*/','* /') + '\n*/\n' + built.outputFiles[0].text);
console.log('Bundled viewer:', [...licenses].join(', '));
