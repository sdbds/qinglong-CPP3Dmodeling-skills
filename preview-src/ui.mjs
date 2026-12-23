import { t } from './i18n.mjs';
import {
  Box, Folder, MonitorPlay, Columns2, RefreshCw, Maximize, Minimize, Layers, ChevronDown, X,
  ListChecks, Radio, Network, Bone, Sun, PersonStanding, ScanFace, Shirt, Footprints, Orbit,
  RotateCcw, ArrowLeftRight, SplitSquareHorizontal, List, SkipBack, Play, SkipForward, Repeat2,
  LockKeyhole, Pause, Check, CheckCheck, CircleCheck, CircleX, TriangleAlert, Eye, EyeOff,
  FileBox, FileImage, ChevronRight, ChevronLeft, Braces, CircleHelp, Clock, MousePointer2, History,
  ShieldCheck, CircleDot, Scan, Images, FileText, ZoomIn, Info, ArrowUpRight, BookOpen, Languages
} from 'lucide';

const icons = {
  box:Box,folder:Folder,playBox:MonitorPlay,split:Columns2,refresh:RefreshCw,expand:Maximize,
  shrink:Minimize,layers:Layers,down:ChevronDown,close:X,checklist:ListChecks,radio:Radio,
  wire:Network,bone:Bone,sun:Sun,body:PersonStanding,face:ScanFace,shirt:Shirt,foot:Footprints,
  orbit:Orbit,reset:RotateCcw,arrows:ArrowLeftRight,wipe:SplitSquareHorizontal,list:List,
  prev:SkipBack,play:Play,next:SkipForward,loop:Repeat2,lock:LockKeyhole,pause:Pause,check:Check,
  verified:ShieldCheck,pass:CircleCheck,fail:CircleX,warning:TriangleAlert,manual:Eye,hidden:EyeOff,
  missing:Clock,error:TriangleAlert,skipped:CircleHelp,model:FileBox,photo:FileImage,forward:ChevronRight,
  back:ChevronLeft,code:Braces,cursor:MousePointer2,history:History,double:CheckCheck,point:CircleDot,
  scan:Scan,images:Images,file:FileText,zoom:ZoomIn,info:Info,open:ArrowUpRight,read:BookOpen,languages:Languages
};

export const $ = selector => document.querySelector(selector);
export const all = selector => [...document.querySelectorAll(selector)];
export const el = (tag, cls='', text) => {
  const e = document.createElement(tag);
  if (cls) e.className=cls;
  if (text != null) e.textContent=text;
  return e;
};
export function icon(key) {
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  for (const [k,v] of Object.entries({viewBox:'0 0 24 24',stroke:'currentColor',fill:'none',
    'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':true})) svg.setAttribute(k,v);
  const spec=icons[key] || icons.info;
  for (const [tag,attrs] of spec[0]==='svg'?spec[2]:spec) {
    const n=document.createElementNS(svg.namespaceURI,tag);
    for (const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
    svg.append(n);
  }
  return svg;
}
export function button(cls, action, ...contents) {
  const btn = el('button',cls);
  btn.append(...contents);
  btn.onclick=action;
  return btn;
}
export function press(elem,flag) {elem.setAttribute('aria-pressed',String(Boolean(flag)))}
export function hint(elem,title) {elem.title=title;elem.setAttribute('aria-label',title);return elem}
export const clock = seconds => String(Math.floor(seconds/60)).padStart(2,'0')+':'+String(Math.floor(seconds%60)).padStart(2,'0');
export const states = {pass:'通过',fail:'未通过',warning:'警告',manual:'人工确认',missing:'未检测',skipped:'已跳过',error:'读取失败'};
export function status(key, label) {
  const badge=el('span','status '+key);
  badge.append(icon(key),label || t(states[key]) || t('未检测'));
  return badge;
}
export function showDialog(title, content) {
  const dlg=$('#dialog');
  $('#dialogTitle').textContent=title;
  $('#dialogContent').replaceChildren(content);
  if (!dlg.open) dlg.showModal();
}
let timer;
export function notify(msg) {
  const tip=$('#notice');
  tip.textContent=msg;
  tip.hidden=false;
  clearTimeout(timer);
  timer=setTimeout(()=>tip.hidden=true,3800);
}
export function init() {
  for(const n of all('[data-i]')) n.replaceWith(icon(n.dataset.i));
  for(const b of all('button[title]')) hint(b,b.title);
  $('#closeDialog').onclick=()=>$('#dialog').close();
  $('#dialog').onclick=e=>{if(e.target===$('#dialog')) $('#dialog').close()};
  $('#dialog').onclose=()=>$('#dialogContent').replaceChildren();
}
