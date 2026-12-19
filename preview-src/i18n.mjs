import messages from './messages.json' with { type: 'json' };

// Chinese is the key; the other languages follow the column order in messages.json.
const translations=['ja','en','ko'];
const languages=['zh',...translations];
const storageKey='qinglong.preview.language';

export function preferred(tags) {
  for(const tag of tags || []) {
    const primary=String(tag).toLowerCase().split(/[-_]/)[0];
    if(languages.includes(primary)) return primary;
  }
  return 'en';
}
function initial(){
  // Tests and the data-only adapters can also run in Node.
  if(typeof document==='undefined') return 'zh';
  try {
    const saved=localStorage.getItem(storageKey);
    if(languages.includes(saved)) return saved;
  } catch { /* Private windows may block storage. */ }
  return preferred(navigator.languages?.length ? navigator.languages : [navigator.language]);
}
export let language=initial();
export function t(key) {
  if(language==='zh' || !Object.hasOwn(messages,key)) return key;
  return messages[key][translations.indexOf(language)] ?? key;
}

export function wordSpace(){
  return language==='en' || language==='ko' ? ' ' : '';
}

export function setLanguage(next) {
  if(!languages.includes(next)) throw new RangeError('Unknown locale');
  language=next;
}

// Bind the static template once. Do not translate file names, JSON, or project data.
export function bindLanguage(onChange) {
  const selector=document.querySelector('#language');
  const bindings=[];
  const walk=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
  while(walk.nextNode()){
    const node=walk.currentNode, key=node.data.trim();
    if(node.parentElement.closest('#language,noscript') || !Object.hasOwn(messages,key)) continue;
    bindings.push(()=>{node.data=t(key)});
  }
  for(const node of document.querySelectorAll('[title],[aria-label]')) {
    for (const attr of ['title','aria-label']) {
      const key=node.getAttribute(attr);
      if(key && Object.hasOwn(messages,key)) bindings.push(()=>node.setAttribute(attr,t(key)));
    }
  }
  function render() {
    document.documentElement.lang=language==='zh'?'zh-CN':language;
    selector.value=language;
    for(const update of bindings) update();
  }
  selector.onchange=()=>{
    setLanguage(selector.value);
    try {localStorage.setItem(storageKey,language)} catch { /* Session only. */ }
    render();
    onChange();
  };
  render();
}
