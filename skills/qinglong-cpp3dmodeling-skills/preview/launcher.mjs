// Windows folder selection belongs to the launcher, not to the HTTP service.
import { spawnSync } from 'node:child_process';
import { createInterface } from 'node:readline/promises';
import path from 'node:path';
import { main } from './preview_server.mjs';

async function choose() {
  const win = process.env.SystemRoot || process.env.WINDIR;
  const ps = win && path.join(win, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
  const dialog = ps && spawnSync(ps, ['-NoProfile','-NonInteractive','-Sta','-Command',
    '[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)\n' +
    '$dir=(New-Object -ComObject Shell.Application).BrowseForFolder(0,"qinglong-CPP3Dmodeling-skills / Project / 项目 / プロジェクト",81,0)\n' +
    'if($dir){[Console]::WriteLine($dir.Self.Path)}'
  ], { windowsHide:true, encoding:'utf8' });
  if (dialog?.status===0) return dialog.stdout.trim();
  const prompt=createInterface({input:process.stdin,output:process.stdout});
  try { return (await prompt.question('项目路径: ')).trim().replace(/^"|"$/g,''); }
  finally { prompt.close(); }
}
try {
  console.log('qinglong-CPP3Dmodeling-skills  /  Qing Long  /  https://github.com/sdbds/qinglong-CPP3Dmodeling-skills');
  const dir=process.argv[2] || await choose();
  if (dir) {
    console.log('只读预览：'+path.basename(path.resolve(dir)));
    await main([path.resolve(dir),'--open']);
  }
} catch(e) {
  console.error('无法启动预览：'+(e.code || e.message));
  process.exitCode=1;
}
