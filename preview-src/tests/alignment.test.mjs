import test from 'node:test';
import assert from 'node:assert/strict';
import { alignPair } from '../alignment.mjs';

function shape(width,height,x0,y0,x1,y1,opaque=false) {
  const data=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++) {
    const fg=x>=x0 && x<=x1 && y>=y0 && y<=y1;
    data.set(fg?[100,15,8,255]:[233,236,242,opaque?255:0],(y*width+x)*4);
  }
  return {data,width,height};
}
function project(layout,x,y){
  return [layout.x+(x+.5)*layout.scale,layout.y+(y+.5)*layout.scale];
}
test('different padding, resolutions and aspect ratios use one subject coordinate system',()=>{
  const a=shape(120,160,28,24,68,124);
  const b=shape(255,240,92,18,172,218);
  const {layers:[left,right]}=alignPair(a,b,'head_front');
  assert.deepEqual(project(left,48,24),project(right,132,18));
  assert.deepEqual(project(left,48,124),project(right,132,218));
  assert.equal(left.scale,2*right.scale);
});
test('the two sides keep distinct reference-only and render-only plate offsets',()=>{
  const ref=shape(120,120,15,10,75,110);
  const ren=shape(120,120,20,10,80,110);
  const plate=shape(120,101,0,0,-1,-1);
  for(let y=0;y<101;y++) for(let x=25;x<=95;x++) {
    const color=x<35?[0,175,220,255]:x>85?[230,55,65,255]:[110,125,140,255];
    plate.data.set(color,(y*120+x)*4);
  }
  const {layers:[a,b]}=alignPair(ref,ren,'head_left',plate);
  const refMid=project(a,45,60);
  const renMid=project(b,50,60);
  assert.equal(renMid[0]-refMid[0],10*a.scale);
  assert.equal(renMid[1],refMid[1]);
});
test('legacy plates use the original opaque boundary without an extra pixel',()=>{
  const ref=shape(120,120,10,10,100,110);
  const ren=shape(120,120,10,10,100,110,true);
  const {layers:[a,b]}=alignPair(ref,ren,'head_left',null,true);
  assert.deepEqual(a,b);
});
test('a real width discrepancy stays visible; an opaque render keeps its own aspect',()=>{
  const a=shape(200,200,30,24,70,126);
  const b=shape(200,200,55,51,145,151,true);
  const {layers:[left,right]}=alignPair(a,b,'body_front');
  assert.equal(left.scale,right.scale);
  assert.ok(Math.abs(project(left,50,24)[1]-project(right,100,50)[1])<1e-6);
  assert.ok(90*right.scale>40*left.scale);
});
test('blank plates do not produce invalid transforms',()=>{
  const blank=shape(160,200,0,0,-1,-1);
  assert.equal(alignPair(blank,blank,'head_back'),null);
});
