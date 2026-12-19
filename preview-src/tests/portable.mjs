// Test a separately extracted distribution, with Node absent from PATH.
// Only the browser test driver uses Playwright. The target directory contains only data.
import {mkdtemp,mkdir,writeFile,readFile,rm,readdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {tmpdir} from 'node:os';
import {once} from 'node:events';
import {strict as assert} from 'node:assert';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createRequire} from 'node:module';
import {setTimeout as delay} from 'node:timers/promises';
import { edge } from './browser-path.mjs';

const [dist,sample,modules=path.resolve(import.meta.dirname,'../node_modules')]=process.argv.slice(2);
const {chromium}=createRequire(path.resolve(modules,'../package.json'))('playwright-core');
const sandbox=await mkdtemp(path.join(tmpdir(),'vrm-preview-test-'));
const project=path.join(sandbox,'只读建模 测试');
const input=path.join(sample,'build');
const read=p=>readFile(path.join(input,p));
const model='build/stage4_assembled.vrm';
const gate='build/qa/stage4/gate.json';
const writes=new Map();
async function set(name, data){
  const file=path.join(project,name);
  await mkdir(path.dirname(file),{recursive:true});
  await writeFile(file,data);
  writes.set(name,createHash('sha256').update(data).digest('hex'));
}
let server,browser;
try {
  const bytes=await read('stage4_assembled.vrm');
  const qaFiles=['gate.json','audit.json','verify_report.json','head_front.png','face_likeness/face_likeness_report.json',
    'face_likeness/eye_closeup_diff.png','face_likeness/face_diff_head_front.png','stage4_dynamic_3light.png'];
  await set(model,bytes);
  for(const name of qaFiles) await set('build/qa/stage4/'+name,await read('qa/stage4/'+name));
  await set('state/pipeline_state.json',JSON.stringify({active_stage:4,character_name:'测试',
    snapshots:{'stage-4':{path:'state/snapshots/stage-4',sha256:Object.fromEntries(writes)}}}));
  const files=await readdir(dist,{recursive:true});
  assert.ok(!files.some(f=>/node_modules|package.json/i.test(f)));
  assert.ok(files.includes('Start.cmd'));
  assert.ok(files.includes('dist'+path.sep+'app.js'));
  const env={SystemRoot:process.env.SystemRoot,Path:path.join(process.env.SystemRoot,'System32'),USERPROFILE:sandbox,TEMP:sandbox,TMP:sandbox};
  server=spawn(path.join(dist,'runtime/node.exe'),['--no-global-search-paths','--no-addons',path.join(dist,'preview_server.mjs'),project],
    {cwd:sandbox,env,windowsHide:true,stdio:['ignore','pipe','inherit']});
  const [msg]=await once(server.stdout,'data',{signal:AbortSignal.timeout(10000)});
  const url=msg.toString().match(/http:\/\/127\.0\.0\.1:\d+\//)?.[0];
  assert.ok(url);
  const getState=async()=> (await (await fetch(url+'api/state')).json()).versions.find(v=>v.detailed);
  const initial=await getState();
  assert.equal(initial.quality,'verified');
  browser=await chromium.launch({executablePath:edge,
    headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-background-networking']});
  const page=await browser.newPage({locale:'zh-CN'});
  const errors=[];
  let loads=0;
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{
    if(/\.vrm$/.test(r.url()))loads++;
    if(/^https?:/.test(r.url()) && !r.url().startsWith(url))errors.push(r.url());
  });
  await page.route('**/*',r=>!/^https?:/.test(r.request().url())||r.request().url().startsWith(url)?r.continue():r.abort());
  await page.goto(url);
  const visible=async selector=>page.locator(selector).first().waitFor({state:'visible',timeout:20000});
  const click=async selector=>page.locator(selector).first().click({timeout:10000});
  await visible('#verification.good');
  const hash=()=>page.locator('#canvasA').evaluate(c=>{
    const gl=c.getContext('webgl2'),buf=new Uint8Array(c.width*c.height*4);
    gl.readPixels(0,0,c.width,c.height,gl.RGBA,gl.UNSIGNED_BYTE,buf);
    let h=0;
    for(let i=0;i<buf.length;i+=64)h=Math.imul(h,11)+buf[i]|0;
    return h;
  });
  assert.notEqual(await hash(),0);
  console.log('Bundled Node and precompiled UI, no node_modules, PATH excludes Node, no external requests');
  await click('[data-shot=face]');
  await click('[data-mode=pbr]');
  await delay(500);
  const last=await hash();
  await set(model,'partial-write');
  await visible('#connection[data-state=offline]');
  assert.equal(await hash(),last);
  console.log('Malformed intermediate export: last good render preserved');
  const changed=Buffer.from(bytes);
  const magic=changed.indexOf(Buffer.from('generator'));
  assert.ok(magic>=0);
  const at=changed.indexOf(34,changed.indexOf(58,magic)+1)+1;
  changed[at]=changed[at]===65?66:65;
  await set(model,changed);
  await visible('#verification:text("过期")');
  assert.ok(loads>=3);
  assert.equal(await page.locator('[data-shot=face]').getAttribute('aria-pressed'),'true');
  assert.equal(await page.locator('[data-mode=pbr]').getAttribute('aria-pressed'),'true');
  assert.equal(await hash(),last);
  await set(model,bytes);
  await visible('#verification.good');
  const before=loads;
  const doc=await read('qa/stage4/gate.json');
  await set(gate,JSON.stringify({status:'FAIL',failures:['change']}));
  await visible('#verification:text("过期")');
  await set(gate,doc);
  await visible('#verification.good');
  assert.equal(loads,before);
  console.log('Live model hot swap, camera and PBR retained, stale detection, independent report refresh OK');
  await click('[data-tab=qa]');
  await click('.issues .link:not(.raw)');
  await visible('.picture img');
  await click('#qaList');
  await click('dialog .checkRow:has-text("多视角")');
  await click('#next');
  await visible('.picture canvas');
  console.log('QA issue jump and real contact-sheet playback OK');
  await browser.close(); browser=null;
  assert.deepEqual(errors,[]);
  const after=await readdir(project,{recursive:true,withFileTypes:true});
  assert.equal(after.filter(f=>f.isFile()).length,writes.size);
  for (const [name,digest] of writes) assert.equal(createHash('sha256').update(await readFile(path.join(project,name))).digest('hex'),digest);
  console.log('No project file created or changed by viewer');
} finally {
  await browser?.close();
  if(server && server.exitCode==null) { const stopped=once(server,'exit');server.kill();await stopped; }
  if(path.dirname(sandbox)===tmpdir() && path.basename(sandbox).startsWith('vrm-preview-test-')) await rm(sandbox,{recursive:true,force:true});
}
