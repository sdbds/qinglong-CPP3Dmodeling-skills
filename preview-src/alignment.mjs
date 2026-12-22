// Two translations and two uniform scales for the wipe, never a deformation or a QA score.
function median(values) {
  values.sort((a,b)=>a-b);
  const i=values.length>>1;
  return values.length%2 ? values[i] : (values[i-1]+values[i])/2;
}

function subject({width:w,height:h,data},view,legacy) {
  const corners=[];
  for(let y=0;y<Math.min(10,h);y++) for(let x=0;x<Math.min(10,w);x++) {
    corners.push(y*w+x,(y+1)*w-1-x);
  }
  const alpha=corners.filter(i=>data[4*i+3]<128).length>=corners.length/2;
  const tolerance=legacy?18:10;
  const [r,g,b]=[0,1,2].map(k=>median(corners.map(i=>data[4*i+k])));
  const rows=[];
  let first=h,last=-1, left=w,right=-1;
  for (let y=0;y<h;y++) {
    let lo=w,hi=-1,count=0;
    for(let x=0,i=4*y*w;x<w;x++,i+=4) {
      if(alpha ? data[i+3]<128 : (data[i]-r)**2+(data[i+1]-g)**2+(data[i+2]-b)**2<=tolerance*tolerance) continue;
      if (lo===w) lo=x;
      hi=x;
      count++;
    }
    if(!count) continue;
    rows[y]={mid:(lo+hi)/2,span:hi-lo+1,count};
    first=Math.min(y,first);last=y;
    left=Math.min(left,lo);right=Math.max(right,hi);
  }
  if(last-first<h*.12 || right<=left) return null;
  // The opaque plate's contour includes the one-pixel transition to the backdrop.
  const border=alpha || legacy?0:1;
  const top=Math.max(0,first-border);
  const bottom=Math.min(h-1,last+border);
  const span=bottom-top;
  const head=view.startsWith('head_');
  const side=/^body_(left|right)$/.test(view);
  const core=rows.filter((row,y)=>{
    const f=(y-top)/span;
    if(row.count<4) return false;
    if(side) return ((f>=.14 && f<.38)||(f>=.82 && f<.95)) && row.span>=span*.03;
    return head ? f>=.15 && f<.68 : f>=.25 && f<.92;
  });
  if(!core.length) return null;
  // In profile, narrow torso and ankle rows are more stable than trailing clothing.
  if(side) core.sort((a,b)=>a.span-b.span);
  const anchors=side?core.slice(0,Math.ceil(core.length*.3)):core;
  const cx=median(anchors.map(row=>row.mid));
  return {rows,top,span,cx,left,right,w,h};
}

// The existing silhouette plate stores common (slate), reference-only (cyan)
// and render-only (red) pixels. Read each plate's own axis; never optimize
// the reference against the model, which would hide real discrepancies.
function plateAxis(subject,plate,render) {
  if(!plate || plate.height<2 || plate.width<2) return;
  const {data,width:w,height:h}=plate;
  const offsets=[];
  for(let y=0;y<h;y++){
    const row=subject.rows[Math.round(subject.top+y*subject.span/(h-1))];
    if(!row || row.count<4) continue;
    let lo=w,hi=-1,count=0;
    for(let x=0,i=y*w*4;x<w;x++,i+=4){
      const rgb=(data[i]<<16)|(data[i+1]<<8)|data[i+2];
      if(rgb!==0x6e7d8c && rgb!==(render?0xe63741:0x00afdc)) continue;
      lo=Math.min(x,lo);hi=x;count++;
    }
    if(count>=4) offsets.push(row.mid+(w-lo-hi)*.5*subject.span/(h-1));
  }
  if(offsets.length<h*.25) return;
  const cx=median(offsets);
  if(cx<subject.left || cx>subject.right ||
      median(offsets.map(x=>Math.abs(x-cx)))>subject.span*.005) return;
  subject.cx=Math.round(cx*2)/2;
}

export function alignPair(reference,render,view='',plate=null,legacy=false) {
  if(!reference || !render) return null;
  const pair=[subject(reference,view,legacy),subject(render,view,legacy)];
  if(pair.some(p=>!p)) return null;
  if(plate) pair.forEach((p,i)=>plateAxis(p,plate,i===1));
  const height=1080, extent=1000;
  const width=Math.max(height,...pair.map(p=>
    Math.ceil(2*Math.max(p.cx-p.left+1,p.right-p.cx+1)*extent/p.span)+50));
  const layers=pair.map(p=>{
    const scale=extent/p.span;
    return {scale,x:width/2-(p.cx+.5)*scale,y:(height-extent)/2-(p.top+.5)*scale,
      width:p.w*scale,height:p.h*scale};
  });
  return {width,height,layers};
}

function pixels(img) {
  if(!img?.naturalWidth || !img?.naturalHeight) return null;
  const surface=document.createElement('canvas');
  const k=Math.min(1,2048/Math.max(img.naturalWidth,img.naturalHeight));
  surface.width=Math.max(1,Math.round(img.naturalWidth*k));
  surface.height=Math.max(1,Math.round(img.naturalHeight*k));
  const ctx=surface.getContext('2d',{willReadFrequently:true});
  ctx.drawImage(img,0,0,surface.width,surface.height);
  const data=ctx.getImageData(0,0,surface.width,surface.height);
  surface.width=surface.height=0;
  return data;
}

export function registerImages(images,step,diff) {
  const layout=alignPair(pixels(images[0]),pixels(images[1]),step.view,diff?pixels(diff):null,step.legacy);
  const layers=images.map((img,i)=>{
    const layer=document.createElement('div');
    layer.className='wipeLayer';
    if(layout) {
      const rect=layout.layers[i];
      img.style.left=100*rect.x/layout.width+'%';
      img.style.top=100*rect.y/layout.height+'%';
      img.style.width=100*rect.width/layout.width+'%';
    }
    layer.append(img);
    return layer;
  });
  return {layers,width:layout?.width || images[0].naturalWidth,height:layout?.height || images[0].naturalHeight};
}
