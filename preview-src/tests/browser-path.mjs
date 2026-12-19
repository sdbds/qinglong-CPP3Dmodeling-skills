import { existsSync } from 'node:fs';
import path from 'node:path';

export const edge = [process.env['ProgramFiles(x86)'], process.env.ProgramFiles, process.env.LOCALAPPDATA]
  .filter(Boolean)
  .map(root => path.join(root, 'Microsoft', 'Edge', 'Application', 'msedge.exe'))
  .find(existsSync);
