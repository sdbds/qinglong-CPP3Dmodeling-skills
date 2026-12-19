// Verify by default. Updating is deliberate, after a reviewed code or viewer change.
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';

const args=process.argv.slice(2);
if(args.length>1 || (args.length && args[0]!=='--update')) throw new Error('Usage: node tools/skill-inventory.mjs [--update]');
const root=path.resolve(import.meta.dirname,'../skills/qinglong-cpp3dmodeling-skills');
const file=path.join(root,'engine_manifest.json');
const doc=JSON.parse(await readFile(file,'utf8'));
const files={};
let total=0;
async function scan(dir='') {
  for(const entry of await readdir(path.join(root,dir),{withFileTypes:true})) {
    const key=path.posix.join(dir,entry.name);
    if(key==='engine_manifest.json'||['__pycache__','node_modules'].includes(entry.name)) continue;
    if(entry.isSymbolicLink()) throw new Error('Not a packaged file: '+key);
    if(entry.isDirectory()){await scan(key);continue}
    if(!entry.isFile() || /\.(exe|dll|pdb|obj|pyc|vrm|glb|zip)$/i.test(key)) throw new Error('Unexpected distribution artifact: '+key);
    const hash=createHash('sha256');
    let bytes=0;
    for await (const data of createReadStream(path.join(root,key))) {hash.update(data);bytes+=data.length}
    files[key]={bytes,sha256:hash.digest('hex')};
    total+=bytes;
  }
}
await scan();
const names=Object.keys(files).sort((a,b)=>a.localeCompare(b,'en'));
const changed=[...new Set([...names,...Object.keys(doc.files)])].filter(k=>files[k]?.sha256!==doc.files[k]?.sha256||files[k]?.bytes!==doc.files[k]?.bytes);
for(const name of changed) console.log('Changed:',name);
if(args[0]==='--update' && (changed.length || doc.total_bytes!==total || doc.file_count!==names.length)){
  doc.file_count=names.length;
  doc.total_bytes=total;
  doc.archived_utc=new Date().toISOString().replace(/\.\d+Z$/,'Z');
  doc.files=Object.fromEntries(names.map(k=>[k,files[k]]));
  await writeFile(file,JSON.stringify(doc,null,2).replaceAll('\n','\r\n')+'\r\n');
} else if(changed.length || doc.total_bytes!==total || doc.file_count!==names.length){
  throw new Error('Skill inventory mismatch');
}
console.log(doc.skill_name,doc.engine_version,names.length+' files',total+' bytes');
