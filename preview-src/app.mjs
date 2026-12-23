import { bindLanguage, language, t } from './i18n.mjs';
import { createViewer, sanitizePngFilename, triggerPngDownload } from './renderer.mjs';
import { buildQA } from './qa_reader.mjs';
import { $, all, el, button, icon, init, press, notify, hint } from './ui.mjs';
import { createPanel, closeDrawer } from './panel.mjs';
import { createPlayer } from './player.mjs';

init();
const stages=['','角色设定','多视图','白模造型','材质贴图','骨骼绑定','面部表情','动作验证','局部修改'];
const segments={base:'底壳',front:'前发',side:'侧发',back:'后发',top:'呆毛 / 头饰'};
const controls={mode:'toon',shot:'body',spin:false,bones:false,wire:false,angle:-28,hair:Object.keys(segments)};
let catalog, v, model, info, reports=[], qa, quality, mode='live', check, viewer, secondary;
let selected='', file='', comparison, cachedModel='', timer, busy=false, queued=false, lastError='', token=0;
let revision='', compareMode='side', diffRaf=0, splitRaf=0, diffImage=null;
const diffBufA=document.createElement('canvas'), diffBufB=document.createElement('canvas');
const diffCtxA=diffBufA.getContext('2d',{willReadFrequently:true});
const diffCtxB=diffBufB.getContext('2d',{willReadFrequently:true});
const diffCtx=$('#canvasDiff').getContext('2d',{alpha:false});
const player=createPlayer(()=>info && viewer,i=>panel.step(i),changeItem);
const panel=createPanel((item)=>enter('qa',item),player);

function title(item,stage=false) {
  const n=item.candidate?.match(/candidate-(\d+)/)?.[1] || item.label.match(/candidate-(\d+)/)?.[1];
  const s=item.kind==='output'?t('正式输出'):item.kind==='live'?t('工作版'):n?t('快照'):t('快照 · ')+item.label;
  return (stage?String(item.stage).padStart(2,'0')+' · ':'') + s + (n?t(' · 候选 ')+n:'');
}
function connection(text,type) {
  $('#connection').textContent=text;
  $('#connection').dataset.state=type;
}
function fill(select,versions,id,stage=false) {
  const opts=versions.map(entry=>new Option(title(entry,stage),entry.id));
  select.replaceChildren(...opts);
  select.value=id;
}
function showStage() {
  const versions=catalog.versions;
  const list=$('#stages');
  list.replaceChildren();
  for(let n=1;n<stages.length;n++){
    const options=versions.filter(x=>x.stage===n);
    if(n===8 && !options.length) continue;
    const preferred=options.find(x=>x.id===catalog.activeId)||options.find(x=>x.kind==='live')||options.at(-1);
    const b=button('stage',()=>select(preferred.id),el('span','number',String(n).padStart(2,'0')),t(stages[n]));
    press(b,n===v.stage);
    if(!preferred) { b.disabled=true;b.title=t('暂无阶段产物'); }
    else if(preferred.approved) {b.append(icon('check'));b.title=t('已批准')}
    else if(preferred.id===catalog.activeId) b.append(el('span','progress',t('当前')));
    list.append(b);
  }
  const options=versions.filter(x=>x.stage===v.stage);
  fill($('#version'),options,v.id);
  press($('#follow'),!selected);
  $('#mobileStage').textContent=String(v.stage).padStart(2,'0')+' '+t(stages[v.stage]);
  const files=$('#models');
  files.replaceChildren();
  for(const f of v.models) {
    const btn=button('',()=>{file=f.path;requestUpdate()},icon('model'),el('span','modelLabel',f.name));
    press(btn,f===model);
    btn.title=f.path;
    files.append(btn);
  }
  $('.models').hidden=!model;
  $('#inspector').hidden=!info;
  const stats=$('#stats');
  stats.replaceChildren();
  if(info) {
    for(const [name,value] of [[t('三角面'),info.triangles.toLocaleString(language)],[t('骨骼'),info.bones || t('无')],[t('高度'),info.height.toFixed(2)+' m']]) {
      stats.append(el('dt','',name),el('dd','',value));
    }
  }
  $('#fileLabel').textContent=model?.path || v.label;
  $('#fileSize').textContent=model?(model.bytes/1048576).toFixed(2)+' MB':'';
  const badge=$('#verification');
  badge.className=quality==='verified'?'good':'caution';
  badge.replaceChildren(icon(quality==='verified'?'verified':'info'),
    reports.length?({verified:t('版本已核验'),stale:t('检查已过期'),unverified:t('版本未确认')})[quality]:t('暂无报告'));
  badge.title=v.label+' · '+(v.candidate || v.id);
  $('[data-tab="compare"]').disabled=!info || !comparisonOptions().length;
  $('[data-tab="qa"]').disabled=!qa.items.length;
}
function select(id) {
  selected=id;
  file='';
  closeDrawer();
  requestUpdate();
}
$('#version').onchange=e=>select(e.target.value);
$('#follow').onclick=()=>select('');
$('#refresh').onclick=()=>{
  if(busy) return;
  lastError='';
  revision='';
  requestUpdate();
};
async function readJSON(url) {
  const r=await fetch(url,{signal:AbortSignal.timeout(12000)});
  if(!r.ok) throw new Error(r.status===503?t('文件更新中'):t('读取失败'));
  return r.json();
}

function pauseCompareSpin() {
  if (mode === 'compare' && controls.spin) {
    controls.spin = false;
    viewer?.setSpin(false);
    press($('#spin'), false);
  }
}
function requestUpdate() {
  clearTimeout(timer);
  if(busy){queued=true;return}
  poll();
}
async function poll() {
  busy=true;
  const setKey=selected+'|'+file;
  try {
    const state=await readJSON('/api/state?version='+encodeURIComponent(selected));
    const next=state.versions.find(x=>x.detailed);
    if(setKey!==selected+'|'+file) return;
    $('#project').textContent=state.project;
    document.title=state.project+' · qinglong-CPP3Dmodeling-skills';
    if(!next) {
      if(v) throw new Error(t('等待项目产物'));
      $('#empty').hidden=false;
      $('#empty').textContent=t('未找到项目产物');
      $('#loading').hidden=true;
      connection(t('等待模型'),'wait');
      return;
    }
    const target=next.models.find(x=>x.path===file)||next.models[0];
    if (model && v.id===next.id && v.candidate===next.candidate && (!file || file===model.path)
        && !next.models.some(x=>x.path===model.path)) {
      throw new Error(t('文件更新中'));
    }
    const key=[next.id,next.rev,target?.rev,state.activeId,state.versions.map(a=>a.id+':'+a.models.map(f=>f.rev).join()).join()].join('|');
    if(key===revision) {
      $('#loading').hidden=true;
      connection(t('实时连接'),'live');
      return;
    }
    const fresh=target && target.url!==cachedModel;
    if(fresh){
      $('#loading').hidden=false;
      $('#loading').textContent=info?t('模型更新中'):t('载入模型');
    }
    const rs=await Promise.all(next.reports.map(async f=>{
      const prev=reports.find(r=>r.url===f.url && !r.error);
      if(prev) return prev;
      try {return {...f,data:await readJSON(f.url)}}
      catch {return {...f,error:true}}
    }));
    if(setKey!==selected+'|'+file) return;
    let metadata;
    if(fresh) {
      viewer ??= await createViewer($('#canvasA'),{
        onChange:camera=>{if(mode==='compare') secondary?.setCamera(camera)},
        onError:e=>notify(e.message),
        onRender:()=>{if(mode==='compare' && compareMode==='diff') scheduleDiff()},
        onUserOrbit:pauseCompareSpin,
      });
      metadata=await viewer.load(target.url);
      cachedModel=target.url;
    }
    if(selected && next.id!==selected) {selected=''; file=''}
    if(!target) cachedModel='';
    const priorV=v;
    const oldCheck=check?.id;
    v=next; catalog=state; reports=rs; model=target; info=target?(metadata||info):null; qa=buildQA(next,rs);
    quality=next.quality==='stale'?'stale':target!==next.models[0] || rs.some(r=>r.error)?'unverified':next.quality;
    revision=key;
    lastError='';
    $('#loading').hidden=true;
    $('#empty').hidden=!!model;
    $('#empty').replaceChildren();
    if(!model) {
      const img=next.images.find(f=>f.name==='head_front.png') || next.images[0];
      if(img) {
        const node=new Image();
        node.src=img.url; node.alt=t('阶段参考图');
        $('#empty').append(node);
      } else $('#empty').textContent=t('本阶段没有模型');
    }
    if(priorV?.stage!==v.stage) {
      controls.shot='body';
      controls.hair=Object.keys(segments);
      if(info) viewer.frame('body');
    }
    showStage();
    const keep=qa.items.find(i=>i.id===oldCheck);
    enter(mode==='compare' && !comparisonOptions().length?'live':mode,keep,false);
    connection(t('实时连接'),'live');
    if(priorV && fresh && priorV.id===v.id) notify(t('模型已更新'));
  } catch(e) {
    const waiting=e.message===t('文件更新中');
    connection(waiting?t('更新中'):v?t('保留旧版'):t('等待重连'),waiting?'wait':'offline');
    $('#loading').hidden=true;
    if (!v) {
      $('#empty').hidden=false;
      $('#empty').textContent=waiting?t('等待读取稳定文件'):t('无法载入项目：')+e.message;
    }
    if(!waiting && lastError!==e.message) {
      if(v) notify(t('保留上次有效画面：')+e.message);
      console.warn(e);
    }
    lastError=e.message;
  } finally {
    busy=false;
    timer=setTimeout(poll,queued?0:document.hidden?3000:1050);
    queued=false;
  }
}

function updateTools() {
  const active=mode!=='qa' && !!info;
  $('#viewTools').hidden=!active || mode==='compare';
  $('#cameraTools').hidden=!active;
  $('#compareTools').hidden=mode!=='compare';
  $('.compareLabels').hidden=mode!=='compare';
  if(!active) {viewer?.setSpin(false);return}
  $('#hair').disabled=!info.hair.length;
  $('#bones').disabled=!info.bones;
  $('#wire').disabled=false;
  $('#angle').value=controls.angle;
  $('#degree').textContent=controls.angle+'°';
  all('[data-mode]').forEach(b=>{
    b.disabled=b.dataset.mode==='toon'&&!info.hasMToon;
    press(b,b.dataset.mode===(info.hasMToon?controls.mode:'pbr'));
  });
  all('[data-shot]').forEach(b=>press(b,b.dataset.shot===controls.shot));
  for(const id of ['wire','bones','spin']) press($('#'+id),controls[id]);
  viewer.setSpin(controls.spin);
  for(const target of [viewer,mode==='compare'?secondary:null].filter(Boolean)) {
    target.setMode(controls.mode);
    target.setLight(controls.angle);
    target.setWire(controls.wire);
    target.setSkeleton(controls.bones);
    target.setHair(controls.hair);
  }
}
function closeMenus() {
  $('#hairMenu').hidden=$('#lightMenu').hidden=true;
  press($('#hair'),false);press($('#light'),false);
}
function hairMenu() {
  const menu=$('#hairMenu');
  const set=parts=>{controls.hair=parts;viewer.setHair(parts); hairMenu()};
  const row=el('div','row');
  row.append(button('',()=>set(Object.keys(segments)),t('全部')),button('',()=>set([]),t('无发')));
  menu.replaceChildren(el('h3','',t('头发分段')),row);
  for(const [id,name] of Object.entries(segments).map(([k,label])=>[k,t(label)])) {
    const checked=controls.hair.includes(id);
    const btn=button('',e=>set(e.shiftKey?[id]:checked?controls.hair.filter(i=>i!==id):[...controls.hair,id]),name,icon(checked?'manual':'hidden'));
    const solo=hint(button('',()=>set([id]),icon('scan')),t('独显')+name);
    btn.disabled=solo.disabled=!info.hair.includes(id);
    press(btn,checked && !btn.disabled);
    const entry=el('div');
    entry.append(btn,solo);
    menu.append(entry);
  }
}
for(const id of ['hair','light']) $('#'+id).onclick=()=>{
  const menu=$('#'+id+'Menu'), open=menu.hidden;
  closeMenus();
  if(id==='hair') hairMenu();
  menu.hidden=!open;press($('#'+id),open);
};
document.addEventListener('click',e=>{if(!e.composedPath().includes($('#viewTools'))) closeMenus()});
for(const key of ['spin','bones','wire']) $('#'+key).onclick=()=>{
  controls[key]=!controls[key];
  updateTools();
};
$('#angle').oninput=e=>{
  controls.angle=Number(e.target.value);
  $('#degree').value=controls.angle+'°';
  viewer.setLight(controls.angle);
};
for(const b of all('[data-mode]')) b.onclick=()=>{controls.mode=b.dataset.mode;updateTools()};
for(const b of all('[data-shot]')) b.onclick=()=>{
  controls.shot=b.dataset.shot;
  viewer.frame(controls.shot);
  updateTools();
};
$('#snapPng').onclick=()=>{
  if(!viewer || !info) return;
  const stem=sanitizePngFilename(model?.name || catalog?.project || 'avatar').replace(/\.png$/i,'');
  if(mode==='compare' && secondary && $('#canvasB').style.visibility!=='hidden') {
    if(compareMode==='diff') {
      if(diffRaf || !$('#canvasDiff').width) renderDiff();
      const out=$('#canvasDiff');
      if(out.width>0 && out.height>0) {
        triggerPngDownload(out.toDataURL('image/png'), `${stem}-diff.png`);
        return;
      }
    } else {
      const a=$('#canvasA'), b=$('#canvasB');
      if(a.width>0 && a.height>0 && b.width>0 && b.height>0) {
        const comp=document.createElement('canvas');
        try {
          if(compareMode==='wipe') {
            comp.width=a.width;
            comp.height=a.height;
            const ctx=comp.getContext('2d');
            const splitFrac=Math.max(0.01,Math.min(0.99,(Number($('#divider').value)||50)/100));
            const splitXA=Math.max(1,Math.min(a.width-1,Math.round(a.width*splitFrac)));
            const splitXB=Math.max(1,Math.min(b.width-1,Math.round(b.width*splitFrac)));
            const okB=secondary.captureToContext(ctx,0,0,splitXB,b.height,0,0,splitXA,a.height);
            const okA=viewer.captureToContext(ctx,splitXA,0,a.width-splitXA,a.height,splitXA,0,a.width-splitXA,a.height);
            if(okA && okB) {
              ctx.fillStyle='rgba(255,255,255,0.85)';
              ctx.fillRect(splitXA-1,0,2,comp.height);
              triggerPngDownload(comp.toDataURL('image/png'), `${stem}-wipe.png`);
              return;
            }
          } else {
            comp.width=b.width+a.width;
            comp.height=Math.max(b.height,a.height);
            const ctx=comp.getContext('2d');
            const okB=secondary.captureToContext(ctx,0,0,b.width,b.height,0,0,b.width,b.height);
            const okA=viewer.captureToContext(ctx,0,0,a.width,a.height,b.width,0,a.width,a.height);
            if(okA && okB) {
              ctx.fillStyle='rgba(187,199,203,0.8)';
              ctx.fillRect(b.width,0,1,comp.height);
              triggerPngDownload(comp.toDataURL('image/png'), `${stem}-compare.png`);
              return;
            }
          }
        } finally {
          comp.width=comp.height=0;
        }
      }
    }
  }
  viewer.snapshotPng(`${stem}.png`);
};
$('#reset').onclick=()=>{
  Object.assign(controls,{shot:'body',wire:false,bones:false,spin:false,hair:Object.keys(segments),angle:-28});
  viewer.reset();
  if(secondary) secondary.setCamera(viewer.getCamera());
  updateTools();
};

function comparisonOptions(){
  if(!model) return [];
  const order=x=>Math.abs(x.stage-v.stage)*10+(x.candidate===v.candidate || x.label===v.candidate?2:0);
  return catalog.versions.filter(x=>x.id!==v.id && x.models.length).reverse().sort((a,b)=>order(a)-order(b));
}
function clearDiff(free=false) {
  if(diffRaf) { cancelAnimationFrame(diffRaf); diffRaf=0; }
  const out=$('#canvasDiff');
  if(free) {
    diffBufA.width=diffBufB.width=out.width=0;
    diffBufA.height=diffBufB.height=out.height=0;
    diffImage=null;
  } else if(out.width && out.height) {
    diffCtx.fillStyle='#000';
    diffCtx.fillRect(0,0,out.width,out.height);
  }
  $('#diffStats').textContent='MAE 0.00 · 0.0%';
}
function scheduleDiff() {
  if(mode!=='compare' || compareMode!=='diff' || !viewer || !secondary) return;
  if($('#canvasB').style.visibility==='hidden') return;
  if(!diffRaf) diffRaf=requestAnimationFrame(renderDiff);
}
function renderDiff() {
  diffRaf=0;
  if(mode!=='compare' || compareMode!=='diff' || !viewer || !secondary) return;
  const a=$('#canvasA'), b=$('#canvasB'), out=$('#canvasDiff');
  if(!a.width || !a.height || !b.width || !b.height || b.style.visibility==='hidden') return;
  if(a.width!==b.width || a.height!==b.height) return;
  const srcW=a.width, srcH=a.height;
  const maxDim=Math.max(srcW,srcH);
  const scale=maxDim>1024?1024/maxDim:1;
  const w=Math.max(1,Math.round(srcW*scale)), h=Math.max(1,Math.round(srcH*scale));
  if(diffBufA.width!==w || diffBufA.height!==h || out.width!==w || out.height!==h) {
    diffBufA.width=diffBufB.width=out.width=w;
    diffBufA.height=diffBufB.height=out.height=h;
    diffImage=diffCtx.createImageData(w,h);
  }
  diffCtxA.fillStyle='#eef2f4';
  diffCtxB.fillStyle='#eef2f4';
  diffCtxA.fillRect(0,0,w,h);
  diffCtxB.fillRect(0,0,w,h);
  diffCtxA.drawImage(a,0,0,w,h);
  diffCtxB.drawImage(b,0,0,w,h);
  const da=diffCtxA.getImageData(0,0,w,h).data;
  const db=diffCtxB.getImageData(0,0,w,h).data;
  const dst=diffImage.data;
  const total=w*h;
  let sumAbs=0, changed=0;
  for(let i=0;i<dst.length;i+=4) {
    const dr=Math.abs(da[i]-db[i]);
    const dg=Math.abs(da[i+1]-db[i+1]);
    const dbv=Math.abs(da[i+2]-db[i+2]);
    sumAbs+=dr+dg+dbv;
    if(dr>=2 || dg>=2 || dbv>=2) changed++;
    dst[i]=dr>15?255:dr<<4;
    dst[i+1]=dg>15?255:dg<<4;
    dst[i+2]=dbv>15?255:dbv<<4;
    dst[i+3]=255;
  }
  diffCtx.putImageData(diffImage,0,0);
  const mae=sumAbs/(total*3);
  const pct=(changed*100)/total;
  $('#diffStats').textContent=`MAE ${mae.toFixed(2)} · ${pct.toFixed(1)}%`;
}
function splitMode(nextMode) {
  compareMode=nextMode;
  if(splitRaf) { cancelAnimationFrame(splitRaf); splitRaf=0; }
  const inCompare=mode==='compare';
  const isWipe=inCompare && nextMode==='wipe';
  const isDiff=inCompare && nextMode==='diff';
  $('#workspace').classList.toggle('wipe',isWipe);
  $('#workspace').classList.toggle('diff',isDiff);
  $('#divider').hidden=$('#seam').hidden=!isWipe;
  $('#canvasDiff').hidden=$('#diffStats').hidden=!isDiff;
  if(!isDiff) clearDiff(true);
  press($('#side'),nextMode==='side');
  press($('#wipe'),nextMode==='wipe');
  press($('#diff'),nextMode==='diff');
  if(inCompare) splitRaf=requestAnimationFrame(()=>{
    splitRaf=0;
    if(mode!=='compare') return;
    viewer.resize();
    secondary?.resize();
    secondary?.setCamera(viewer.getCamera());
    if(compareMode==='diff') scheduleDiff();
  });
}
function moveLine(percent) {
  const n=Math.max(1,Math.min(99,percent));
  $('#divider').value=n;
  $('#workspace').style.setProperty('--split',n+'%');
}
$('#divider').oninput=e=>moveLine(e.target.value);
$('#divider').onpointerdown=e=>{
  const input=e.currentTarget;
  input.setPointerCapture(e.pointerId);e.preventDefault();
  input.onpointermove=ev=>{
    const rect=$('#workspace').getBoundingClientRect();
    moveLine(100*(ev.clientX-rect.x)/rect.width);
  };
  input.onlostpointercapture=()=>input.onpointermove=null;
};
$('#side').onclick=()=>splitMode('side');
$('#wipe').onclick=()=>splitMode('wipe');
$('#diff').onclick=()=>splitMode('diff');
$('#compareVersion').onchange=e=>compare(e.target.value);
async function compare(id) {
  const seq=++token;
  const options=comparisonOptions();
  comparison=options.find(x=>x.id===id)||options[0];
  if(!comparison) return enter('live');
  const chosen=comparison.models.find(x=>x.name===model.name) || comparison.models[0];
  fill($('#compareVersion'),options,comparison.id,true);
  $('#labelA').textContent=t('当前 · ')+title(v,true);
  $('#labelB').textContent=t('对照加载中');
  $('#viewB').hidden=false;
  $('#canvasB').style.visibility='hidden';
  clearDiff();
  splitMode(compareMode);
  try {
    secondary ??= await createViewer($('#canvasB'),{
      onChange:state=>{ if(mode==='compare') viewer.setCamera(state) },
      onError:e=>notify(e.message),
      onRender:()=>{ if(mode==='compare' && compareMode==='diff') scheduleDiff() },
      onUserOrbit:()=>{ pauseCompareSpin(); viewer?.markManualOrbit?.(); },
    });
    if(seq!==token) return;
    await secondary.load(chosen.url);
    if(seq!==token) return;
    secondary.resize();
    secondary.setCamera(viewer.getCamera());
    $('#labelB').textContent=t('对照 · ')+title(comparison,true);
    $('#labelB').title=chosen.path;
    $('#canvasB').style.visibility='';
    updateTools();
    if(compareMode==='diff') scheduleDiff();
  } catch(e) {
    if(seq===token) {
      clearDiff();
      $('#labelB').textContent=t('对照文件不可用');
      notify(e.message);
    }
  }
}
function changeItem(delta,play,fromEnd) {
  if (!check || !qa.items.length) return;
  const items=qa.items;
  const item=items[(items.indexOf(check)+delta+items.length)%items.length];
  enter('qa',item,play,fromEnd?item.steps.length-1:0);
}
function enter(name, item,play=true,idx=0) {
  closeDrawer();closeMenus();
  if(name==='qa' && !qa?.items.length || name==='compare' && !comparisonOptions().length) name='live';
  player.stop();
  mode=document.body.dataset.tab=name;
  for(const canvas of all('.surface canvas')) {
    canvas.dataset.insets=mode==='compare'?'69,59':mode==='qa'?'23,0':'5,59';
  }
  check=name==='qa'?(item ||qa.items.find(x=>x.status==='fail')||qa.items[0]):null;
  $('#viewA').hidden=!model;
  $('#viewB').hidden=true;
  for(const btn of all('[data-tab]')) press(btn,btn.dataset.tab===mode);
  if(name!=='compare') {
    token++;
    splitMode(compareMode);
    secondary?.dispose();
    secondary=null;
  }
  updateTools();
  panel.render(v,qa,reports,quality,check);
  if(name==='qa') player.start(check,idx,play,qa.items.length);
  if(name==='compare') compare(comparison?.id);
  // Measure after restoring the player. Equal-height QA steps won't trigger ResizeObserver.
  viewer?.resize();
}
all('[data-tab]').forEach(b=>b.onclick=()=>{ if(v) enter(b.dataset.tab) });
for (const btn of all('[data-drawer]')) btn.onclick=()=>{
  if(document.body.dataset.drawer===btn.dataset.drawer) closeDrawer();
  else {document.body.dataset.drawer=btn.dataset.drawer;$('#backdrop').hidden=false}
};
for (const btn of all('.dismiss,#backdrop')) btn.onclick=closeDrawer;
document.addEventListener('keydown',e=>{ if(e.key==='Escape'){closeDrawer();closeMenus()} });
document.addEventListener('visibilitychange',()=>{if(!document.hidden)requestUpdate()});
$('#fullscreen').onclick=async()=>{
  try {
    if(document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {notify(t('此窗口不支持全屏'))}
};
function updateFullscreen(){
  const on=!!document.fullscreenElement;
  hint($('#fullscreen'),on?t('退出全屏'):t('全屏')).replaceChildren(icon(on?'shrink':'expand'));
}
document.addEventListener('fullscreenchange',updateFullscreen);
bindLanguage(()=>{
  updateFullscreen();
  if(!v) {requestUpdate();return}
  if($('#connection').dataset.state==='live') connection(t('实时连接'),'live');
  qa=buildQA(v,reports);
  check=qa.items.find(x=>x.id===check?.id) || null;
  showStage();
  if(!$('#hairMenu').hidden) hairMenu();
  panel.render(v,qa,reports,quality,check);
  if(check) player.relabel(check,qa.items.length);
  if(mode==='compare' && comparison) {
    fill($('#compareVersion'),comparisonOptions(),comparison.id,true);
    $('#labelA').textContent=t('当前 · ')+title(v,true);
    $('#labelB').textContent=t('对照 · ')+title(comparison,true);
  }
  viewer?.resize();
});
requestUpdate();
