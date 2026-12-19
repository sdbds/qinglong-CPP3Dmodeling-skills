// Development-only browser checks; the portable release never imports this file.
import {createRequire} from 'node:module';
import path from 'node:path';
import { edge } from './browser-path.mjs';
import {mkdir} from 'node:fs/promises';
import {strict as assert} from 'node:assert';
import {startServer} from '../../skills/qinglong-cpp3dmodeling-skills/preview/preview_server.mjs';

const [project,modules,outArg,external]=process.argv.slice(2);
const {chromium}=createRequire(modules?path.resolve(modules,'../package.json'):import.meta.url)('playwright-core');
const out=path.resolve(outArg);
await mkdir(out,{recursive:true});
const server=external?{url:external,close:()=>{}}:await startServer(project);
const errors=[];
let browser;
try {
  browser=await chromium.launch({executablePath:edge,headless:true,
    args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-background-networking','--disable-component-update']});
  const page=await browser.newPage({locale:'zh-CN',viewport:{width:1440,height:900}});
  page.on('pageerror',err=>{console.error(err);errors.push(err.message)});
  page.on('console',msg=>{if(['warning','error'].includes(msg.type()))console.log(msg.type(),msg.text().slice(0,200))});
  page.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith(server.url)) errors.push(r.url())});
  const snap=async tag=>{await page.screenshot({path:path.join(out,tag+'.png')})};
  const click=async s=>page.locator(s).first().click({timeout:8000});
  const wait=ms=>page.waitForTimeout(ms);
  const visible=s=>page.locator(s).first().waitFor({state:'visible',timeout:30000});
  const pixels=(selector='#canvasA')=>page.locator(selector).evaluate(canvas=>{
    const gl=canvas.getContext('webgl2');
    const buf=new Uint8Array(canvas.width*canvas.height*4);
    gl.readPixels(0,0,canvas.width,canvas.height,gl.RGBA,gl.UNSIGNED_BYTE,buf);
    let count=0,hash=0;
    for(let i=0;i<buf.length;i+=32){
      if(buf[i+3]>120 && buf[i+1]<190)count++;
      hash=(Math.imul(hash,31)+buf[i]+buf[i+1]+buf[i+2])|0;
    }
    return {count,hash,w:canvas.width,h:canvas.height,err:gl.getError()};
  });
  await page.goto(server.url);
  await visible('#fileLabel:not(:empty)').catch(async err=>{console.log(await page.locator('body').innerText());throw err});
  await wait(600);
  console.log('live',await pixels());
  await snap('desktop');
  assert.ok((await pixels()).count>100);
  await click('[data-shot=face]');
  await wait(500);await snap('face');
  await click('#spin');
  const a=await pixels();
  await wait(650);
  assert.notEqual(a.hash,(await pixels()).hash);
  await click('#reset');
  await click('[data-tab=qa]');
  await wait(1000);await snap('qa');
  await click('.issues .link:not(.raw)');
  await visible('.picture img');await snap('evidence');
  await click('[data-tab=compare]');
  await visible('#labelB:text("对照 ·")');
  await wait(500);await snap('compare');
  console.log('compare',await pixels('#canvasB'));
  assert.ok((await pixels('#canvasB')).count>100);
  await click('#wipe');await wait(350);await snap('wipe');
  await click('[data-tab=live]');
  await page.setViewportSize({width:1280,height:720});await wait(500);await snap('compact');
  await page.setViewportSize({width:390,height:844});await wait(500);await snap('mobile');
  console.log('mobile',await pixels());
  assert.ok((await pixels()).count>100);
  await click('[data-drawer=right]');await snap('drawer');
  await click('.checkRow');
  await wait(400);await snap('mobileQA');
  await click('#next');await visible('.picture img');await snap('mobileWipe');
  await click('[data-tab=live]');
  await click('[data-drawer=left]');
  await click('#stages .stage:nth-child(2)');
  await visible('#empty img');await wait(200);await snap('stage2');
  await click('[data-drawer=left]');
  await click('#stages .stage:nth-child(3)');
  await visible('#fileLabel:text("stage3")');
  console.log('stage3',await pixels());
  await snap('stage3');
  assert.deepEqual(errors,[]);
} finally {await browser?.close();await server.close()}
