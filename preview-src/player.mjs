import { t } from './i18n.mjs';
import { $, button, clock, el, hint, icon, press, showDialog } from './ui.mjs';
import { registerImages } from './alignment.mjs';

export function createPlayer(getViewer, onStep, onChangeItem) {
  const panel=$('#player'), display=$('#evidence'), seek=$('#seek');
  let track=[], current=-1, pos=0, total=0, playing=false, loop=false;
  let last=0, frame, generation=0, pending=false, anim, currentItem;
  let sheet, fade=true;

  function setMode(useFade) {
    fade=useFade;
    press($('#fadeMode'),fade);
    press($('#wipeMode'),!fade);
    if (track[current]?.kind==='comparison') anim?.(progress());
  }
  $('#fadeMode').onclick=()=>setMode(true);
  $('#wipeMode').onclick=()=>setMode(false);

  function transport(value) {
    playing=value;
    last=performance.now();
    cancelAnimationFrame(frame);
    hint($('#play'),playing?t('暂停'):t('播放')).replaceChildren(icon(playing?'pause':'play'));
    if (playing) frame=requestAnimationFrame(tick);
  }
  function tick(now) {
    if (!pending) pos+=Math.max(0,Math.min(0.15,(now-last)/1000))*Number($('#speed').value);
    last=now;
    if (pos>=total) {
      if (loop) pos=0;
      else { pos=total; transport(false); }
    }
    update();
    if(playing) frame=requestAnimationFrame(tick);
  }
  function progress() {
    const step=track[current];
    return Math.min(1,Math.max(0,(pos-step.start)/step.duration));
  }
  function update() {
    seek.value=String(pos);
    $('#clock').textContent=clock(pos)+' / '+clock(total);
    const index=track.findLastIndex(s=>s.start<=pos);
    if(index===-1) return;
    if(current!==index) {
      current=index;
      pending=true;
      const token=++generation;
      anim=null;
      onStep(current);
      paint(track[index],token).catch(()=>{
        if(token===generation) displayText(t('此画面暂不可用'));
      }).finally(()=>{
        if(token===generation) { pending=false; anim?.(progress()); }
      });
    } else anim?.(progress());
  }
  function displayText(text) {
    display.hidden=false;
    display.replaceChildren(el('p','textFrame',text));
  }
  async function paint(step,token) {
    const viewer=getViewer();
    $('#comparisonModes').hidden=step.kind!=='comparison';
    $('#typeLabel').hidden=step.kind==='comparison';
    $('#step').textContent=(current+1)+' / '+track.length+'　'+step.label;
    $('#stepDescription').textContent=step.description || currentItem.purpose;
    $('#typeLabel').textContent=({image:t('实测画面'),comparison:t('参考与渲染'),demo:t('原理演示'),text:t('报告说明')})[step.kind];
    $('#typeLabel').dataset.kind=step.kind;
    if (step.kind==='demo') {
      display.replaceChildren();
      display.hidden=true;
      if(!viewer) return displayText(t('此版本没有可演示的模型'));
      if(step.preset==='clip') {
        $('#typeLabel').textContent=t('动作文件回放');
        await viewer.loadClip(step.url);
        if(token!==generation) return;
      }
      const draw=t=>viewer.demo(step.preset,t,step.options || {});
      if (draw(progress())===false) return displayText(t('当前模型不支持这项演示'));
      anim=draw;
      return;
    }
    viewer?.demo(null);
    if(step.kind==='text') return displayText(step.description || currentItem.summary || currentItem.title);
    if (step.crop && sheet?.url!==step.url) sheet=null;
    if (!step.crop || !sheet) displayText(t('载入画面…'));
    async function decode(url) {
      if (step.crop && sheet?.url===url) return sheet.img;
      const img=new Image();
      img.alt=step.label;
      img.src=url;
      await img.decode();
      if (step.crop && generation===token) sheet={img,url};
      return img;
    }
    const [imgs,plate]=await Promise.all([
      Promise.all((step.urls || [step.url]).map(decode)),
      step.plate?decode(step.plate).catch(()=>null):null
    ]);
    if(token!==generation) return;
    const [first,second]=imgs;
    const registered=second?registerImages(imgs,step,plate):null;
    const holder=el('div','picture');
    let w=first.naturalWidth,h=first.naturalHeight;
    if(registered) {
      w=registered.width;
      h=registered.height;
      holder.append(...registered.layers);
    } else if(step.crop) {
      const {index,cols,rows}=step.crop;
      if(w<cols || h<rows || index>=cols*rows) throw new Error('Unknown sheet');
      w=Math.floor(w/cols);
      h=Math.floor(h/rows);
      const tile=el('canvas');
      tile.width=w; tile.height=h;
      tile.getContext('2d').drawImage(first,index%cols*w,Math.floor(index/cols)*h,w,h,0,0,w,h);
      holder.append(tile);
      $('#typeLabel').textContent=t('实测分帧');
    } else {
      holder.append(first);
      if(step.label.includes(t('参考图'))) $('#typeLabel').textContent=t('参考图');
    }
    holder.style.aspectRatio=w+'/'+h;
    holder.style.width='min(100%, '+(100*w/h)+'cqh)';
    display.replaceChildren(holder);
    if(second) {
      const overlay=registered.layers[1];
      const marker=el('div','wipeMarker');
      const refTag=el('span','refTag',t('参考图'));
      const renTag=el('span','renTag',t('渲染图'));
      const slider=el('input');
      slider.type='range';
      slider.max='100';
      slider.step='any';
      slider.setAttribute('aria-label',t('参考图与渲染图的分界'));
      const wipe=f=>{
        const clamped=Math.max(0,Math.min(1,f));
        const p=100*clamped+'%';
        overlay.style.clipPath='inset(0 0 0 '+p+')';
        marker.style.left=p;
        slider.value=String(clamped*100);
      };
      anim=t=>{
        marker.hidden=slider.hidden=fade;
        if(fade) {
          // Keep the reference fully opaque under the render so the midpoint
          // is a true 50/50 mix. Hold each endpoint for 20% of the step.
          const u=Math.max(0,Math.min(1,(t-.2)/.6));
          const mix=u*u*(3-2*u);
          overlay.style.clipPath='none';
          overlay.style.opacity=mix;
          refTag.style.opacity=Math.min(1,2*(1-mix));
          renTag.style.opacity=Math.min(1,2*mix);
        } else {
          overlay.style.opacity=refTag.style.opacity=renTag.style.opacity=1;
          wipe(0.5-0.5*Math.cos(t*Math.PI*2));
        }
      };
      slider.oninput=()=>{
        transport(false);
        const f=Math.max(0,Math.min(1,(Number(slider.value)||0)/100));
        pos=track[current].start+track[current].duration*Math.acos(Math.max(-1,Math.min(1,1-2*f)))/(2*Math.PI);
        seek.value=pos;
        $('#clock').textContent=clock(pos)+' / '+clock(total);
        wipe(f);
      };
      holder.append(marker,slider,refTag,renTag);
    } else {
      display.append(hint(button('magnify',()=>{
        transport(false);
        const img=new Image();
        img.src=first.src;
        img.alt=step.label;
        img.className='original';
        img.onclick=()=>img.classList.toggle('native');
        showDialog(step.asset || step.label,img);
      },icon('zoom')),t('查看原图')));
    }
  }
  function go(index,play=false) {
    if (!track[index]) return;
    pos=track[index].start;
    transport(play);
    update();
  }
  function stop() {
    generation++;
    sheet=null;
    anim=null;
    current=-1;
    track=[];
    transport(false);
    getViewer()?.demo(null);
    display.hidden=panel.hidden=$('#qaHeader').hidden=true;
    display.replaceChildren();
  }
  function start(item,idx=0,auto=true,itemCount=1,at=null) {
    stop();
    currentItem=item;
    panel.hidden=$('#qaHeader').hidden=false;
    $('#qaTitle').textContent=item.title;
    $('#prevItem').disabled=$('#nextItem').disabled=itemCount<2;
    total=0;
    track=item.steps.map(s=>{
      const start=total;
      total=Math.round((total+s.duration)*1000)/1000;
      return {...s,start};
    });
    seek.max=total;
    if(at===null) go(idx,auto);
    else {pos=Math.max(0,Math.min(total,at));transport(auto);update()}
  }
  $('#play').onclick=()=>{
    if(!playing && pos>=total) go(0);
    transport(!playing);
  };
  function advance(delta) {
    const next=current+delta;
    if(track[next]) go(next,playing);
    else onChangeItem(delta,playing,delta<0);
  }
  $('#prev').onclick=()=>advance(-1);
  $('#next').onclick=()=>advance(1);
  $('#prevItem').onclick=()=>onChangeItem(-1,playing,false);
  $('#nextItem').onclick=()=>onChangeItem(1,playing,false);
  $('#loop').onclick=()=>press($('#loop'),loop=!loop);
  seek.oninput=()=>{ pos=Number(seek.value); transport(false); update(); };
  return {start,stop,go,pause:()=>transport(false),get current(){return current},
    relabel:(item,count)=>start(item,current,playing,count,pos)};
}
