import {strict as assert} from 'node:assert';
import { edge } from './browser-path.mjs';
import {mkdir} from 'node:fs/promises';
import path from 'node:path';
import {chromium} from 'playwright-core';
import {startServer} from '../../skills/qinglong-cpp3dmodeling-skills/preview/preview_server.mjs';

const [project,out,external]=process.argv.slice(2);
const server=external?{url:external,close(){}}:await startServer(project);
const labels={en:'Live preview',ja:'プレビュー',zh:'实时预览',ko:'실시간 미리보기'};
const locales={ko:'ko-KR',en:'en-GB',ja:'ja-JP',zh:'zh-TW'};
const errors=[];
let browser;
try{
  await mkdir(out,{recursive:true});
  browser=await chromium.launch({executablePath:edge,headless:true,
    args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-background-networking']});
  for (const [lang,locale] of Object.entries(locales)){
    const page=await browser.newPage({locale,viewport:{width:1440,height:900}});
    page.on('pageerror',e=>{console.error(e);errors.push(e.message)});
    page.on('console',m=>{if(m.type()==='error'||m.type()==='warning'&&!m.text().includes('GPU stall'))console.log(m.text().slice(0,240))});
    let loads=0;
    page.on('request',r=>{
      if(r.url().endsWith('.vrm')) loads++;
      if(/^https?:/.test(r.url()) && !r.url().startsWith(server.url))errors.push(r.url());
    });
    await page.goto(server.url);
    await page.waitForSelector('#fileLabel:not(:empty)',{state:'attached',timeout:15000}).catch(async e=>{
      console.log((await page.locator('body').innerText()).slice(0,600));
      throw e;
    });
    const snap=async name=>page.screenshot({path:path.join(out,lang+'-'+name+'.png')});
    const verify=async key=>{
      assert.equal(await page.inputValue('#language'),key);
      assert.equal(await page.getAttribute('html','lang'),key==='zh'?'zh-CN':key);
      assert.equal((await page.textContent('nav [data-tab=live]')).trim(),labels[key]);
    };
    await verify(lang);
    assert.equal(await page.textContent('h1'),'qinglong-CPP3Dmodeling-skills');
    assert.equal(await page.getAttribute('.credits a:last-child','href'),'https://github.com/sdbds/qinglong-CPP3Dmodeling-skills');
    await page.waitForTimeout(420);
    const pixels=await page.locator('#canvasA').evaluate(c=>{
      const gl=c.getContext('webgl2'),b=new Uint8Array(c.width*c.height*4);
      gl.readPixels(0,0,c.width,c.height,gl.RGBA,gl.UNSIGNED_BYTE,b);
      let n=0;
      for(let i=3;i<b.length;i+=64) if(b[i]>175)n++;
      return n;
    });
    assert.ok(pixels>80);
    await snap('desktop');
    for(const width of [1440,1200,1024,900,752,640,390,320]){
      await page.setViewportSize({width,height:820});
      const bad=await page.evaluate(()=>{
        const rect=sel=>document.querySelector(sel).getBoundingClientRect();
        const brand=rect('.brand'),right=rect('.connection'),nav=rect('nav');
        const problems=[];
        if(brand.right>right.left || right.right>innerWidth || nav.right>innerWidth+1 ||
           nav.left<0 || (nav.top<brand.bottom && (nav.left<brand.right || right.left<nav.right)))problems.push('header');
        for (const n of document.querySelectorAll('nav button,.brand h1,#cameraTools button,#cameraTools,.connection,.stage,.filters,.checkRow,.itemTitle')) {
          if(n.clientWidth && n.scrollWidth>n.clientWidth+2) problems.push(n.textContent.trim());
        }
        return problems;
      });
      if(bad.length)errors.push({lang,width,bad});
      if(width===390 || width===752 || width===1024) await snap(width);
    }
    await page.setViewportSize({width:1366,height:768});
    await page.click('[data-tab=qa]');
    await page.click('#play');
    const initial=await page.inputValue('#seek');
    const before=loads;
    for (const choice of [...Object.keys(locales).filter(k=>k!==lang),lang]){
      await page.selectOption('#language',choice);
      await verify(choice);
      assert.equal(await page.inputValue('#seek'),initial);
    }
    await page.click('#next');
    await page.waitForSelector('.picture img');
    assert.equal(loads,before);
    await snap('qa');
    const saved=lang==='ko'?'en':'ko';
    await page.selectOption('#language',saved);
    await page.reload();
    await verify(saved);
    console.log(lang,'default, live change, QA, reload, desktop pixels',pixels);
    await page.close();
  }
  assert.deepEqual(errors,[]);
}finally{
  await browser?.close();
  await server.close();
}
