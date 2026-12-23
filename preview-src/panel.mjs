import { t } from './i18n.mjs';
import { $, all, button, el, hint, icon, press, status, showDialog } from './ui.mjs';

const symbols={priors:'face',face:'face', body:'body',texture:'shirt',silhouette:'scan',audit:'wire',pbr:'box',verify:'sun',
  geometry:'layers',validator:'file',viewer:'playBox',hair:'layers',clearance:'scan',topology:'wire',intake:'body',views:'images'};

export function createPanel(openQA, player) {
  const root=$('#report');
  let data,version,reports,quality,filter='all';
  function source(path) {
    const r=reports.find(it=>it.path===path);
    if(!r) return;
    const text=el('pre','',JSON.stringify(r.data,null,2) || t('报告无法读取'));
    showDialog(r.path,text);
  }
  function checks() {
    const list=el('div','checkList');
    for (const item of data.items) {
      if (filter==='fail' && item.status!=='fail') continue;
      if (filter==='warning' && !item.warningCount && item.status!=='warning') continue;
      const row=button('checkRow',()=>{
        $('#dialog').close();
        openQA(item);
      },icon(symbols[item.id] || 'checklist'),el('span','itemTitle',item.title),status(item.status),icon('forward'));
      row.title=item.summary;
      list.append(row);
    }
    return list;
  }
  function overview() {
    root.replaceChildren();
    const failed=data.items.filter(i=>i.status==='fail').length;
    const warn=data.items.filter(i=>i.warningCount || i.status==='warning').length;
    const filters=el('div','filters');
    if((!warn && filter==='warning') || (!failed && filter==='fail')) filter='all';
    for(const [key,text,n] of [['all',t('全部'),data.items.length],['fail',t('未通过'),failed],['warning',t('警告'),warn]]) {
      const btn=button('',()=>{filter=key;overview()},text,el('small','',n));
      press(btn,filter===key);
      btn.disabled=!n;
      filters.append(btn);
    }
    if(data.items.length) root.append(filters,checks());
    else root.append(el('p','quiet',t('当前版本暂无检查记录')));
    if (data.source) {
      const link=button('link source',()=>source(data.source),icon('file'),t('门禁原始报告'),icon('open'));
      root.append(link);
    }
    const film=el('section','film');
    const strip=el('div','strip');
    const isMask=f=>/(?:^|[\\/])masks[\\/]/.test(String(f.path || ''));
    const pictures=version.images.filter(f=>!f.ref && !isMask(f));
    const seen=new Set();
    for (const [key,label] of [['head_front',t('正面')],['head_left',t('左侧')],['head_back',t('背面')],['body_front',t('全身')],['body_left',t('侧身')]]) {
      const img=pictures.find(f=>f.name===key+'.png') || version.images.find(f=>f.name===key+'.png' && !isMask(f));
      if(!img || seen.has(img.url)) continue;
      seen.add(img.url);
      const pic=new Image();
      pic.alt=label;
      pic.src=img.url;
      const thumb=button('',()=>{
        const full=pic.cloneNode();
        full.className='original';
        full.onclick=()=>full.classList.toggle('native');
        showDialog(img.path,full);
      },pic);
      thumb.title=(img.ref?t('参考图 · '):t('渲染图 · '))+label;
      strip.append(thumb);
      if(seen.size===3) break;
    }
    if (seen.size) {
      film.append(el('h3','',t('检查画面')),strip);
      root.append(film);
    }
    if(data.items.length) {
      const action=button('primary',()=>openQA(data.items.find(i=>i.status==='fail') || data.items[0]),icon('play'),t('播放检查演示'));
      const bar=el('div','actionBar');
      bar.append(action);
      root.append(bar);
    }
  }
  function detail(item) {
    root.replaceChildren();
    const head=el('section','description');
    const row=el('div','row');
    row.append(button('link',pick,icon('list'),t('全部检查')),status(item.status));
    head.append(row,el('h2','',item.title),el('p','',item.purpose),el('div','summary',item.summary));
    if(item.source) head.append(button('link',()=>source(item.source),icon('file'),t('查看原始报告'),icon('open')));
    const sequence=el('section','sequence');
    sequence.append(el('h3','',t('演示步骤')));
    item.steps.forEach((step,i)=>{
      const kind={image:'photo',comparison:'split',demo:'box',text:'file'}[step.kind];
      const b=button('seq',()=>{player.go(i,true);closeDrawer()},icon(kind),el('span','',step.label));
      b.dataset.idx=i;
      sequence.append(b);
    });
    root.append(head);
    for (const [name,issues] of [[t('未通过项'),item.issues],[t('警告'),item.warnings]]) {
      if (!issues.length) continue;
      const wrap=el('details','issues');
      wrap.open=name===t('未通过项');
      wrap.append(el('summary','',name+' · '+issues.length));
      for(const issue of issues) {
        const box=el('article');
        box.append(el('strong','',issue.label),el('p','',issue.description));
        const links=el('div','row');
        if(issue.stepIndex!=null) links.append(button('link',()=>{player.go(issue.stepIndex);closeDrawer()},icon('scan'),t('定位画面')));
        links.append(button('link raw',()=>showDialog(issue.label,el('pre','',issue.original)),t('原文')));
        box.append(links);
        wrap.append(box);
      }
      root.append(wrap);
    }
    root.append(sequence);
    $('#right').scrollTop=0;
  }
  function pick() {
    if (!data?.items?.length) return;
    player.pause();
    filter='all';
    showDialog(t('选择检查项目'),checks());
  }
  function render(v,q,rs,state,item) {
    version=v; data=q; reports=rs; quality=state;
    const note=$('#qualityNote');
    note.hidden=quality==='verified' || !reports.length;
    note.textContent=quality==='stale'?t('模型或证据已更新，以下为旧报告。'):t('版本未核实，以下为报告记录。');
    $('#gateStatus').replaceChildren();
    if(data.status!=='missing' && quality==='verified') $('#gateStatus').append(status(data.status));
    if(item) detail(item); else overview();
  }
  $('#qaList').onclick=pick;
  return {render,step:index=>all('.seq').forEach(b=>press(b,Number(b.dataset.idx)===index))};
}

export function closeDrawer() {
  delete document.body.dataset.drawer;
  $('#backdrop').hidden=true;
}
