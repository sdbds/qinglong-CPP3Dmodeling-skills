#!/usr/bin/env node
/**
 * Bundle a self-contained, zero-server offline WebGL 2 preview HTML for any VRM 1.0 / GLB model.
 *
 * Usage:
 *   node build_preview.mjs <model.vrm|glb> <out.html> [--title "Avatar Preview"]
 */
import fs from 'node:fs';
import { randomUUID } from 'node:crypto';
import { readFile, rename, stat, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { diagnostic, displayPath } from './report_paths.mjs';

const USAGE = 'Usage: node build_preview.mjs <model.vrm|glb> <out.html> [--title "Avatar Preview"]';
const MAX_MODEL_BYTES = 350 * 1024 * 1024;
const REGEX_PRECEDING_KEYWORDS = new Set([
  'return', 'case', 'throw', 'in', 'instanceof', 'typeof', 'void',
  'delete', 'new', 'do', 'else', 'of', 'yield', 'await',
]);
const COND_PAREN_KEYWORDS = new Set(['if', 'while', 'for', 'with']);

function isIdentStart(ch) {
  const c = ch.charCodeAt(0);
  return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95 || c === 36 || c >= 128;
}

function isIdentPart(ch) {
  const c = ch.charCodeAt(0);
  return isIdentStart(ch) || (c >= 48 && c <= 57);
}

function isCloseScriptAt(code, idx) {
  return (
    code[idx] === '<' &&
    code[idx + 1] === '/' &&
    code.slice(idx + 2, idx + 8).toLowerCase() === 'script'
  );
}

function sanitizeCommentText(text) {
  return text
    .replace(/<\/script/gi, m => '<\\/' + m.slice(2))
    .replace(/<!--/g, '<! --')
    .replace(/-->/g, '-- >');
}

/**
 * Lexically escape `</script`, `<!--`, and `-->` in JavaScript intended for an inline
 * HTML5 `<script>` element without altering runtime semantics or breaking JS syntax.
 */
export function escapeInlineScript(code) {
  if (!code || (!/<\/script/i.test(code) && !code.includes('<!--') && !code.includes('-->'))) {
    return code;
  }
  const n = code.length;
  const out = [];
  let segStart = 0;
  let i = 0;
  let exprAllowed = true;
  let atLineStart = true;
  let lastWord = '';
  let prevWasDot = false;
  const parenStack = [];
  const tplBraceDepths = [];

  const flushTo = pos => {
    if (pos > segStart) out.push(code.slice(segStart, pos));
  };

  const scanStringOrRegex = (quote, isRegex) => {
    let inClass = false;
    while (i < n) {
      const ch = code[i];
      if (ch === '\\' && i + 1 < n) {
        if (
          code[i + 1] === '<' &&
          (code.startsWith('<!--', i + 1) || isCloseScriptAt(code, i + 1))
        ) {
          flushTo(i);
          out.push('\\x3c');
          i += 2;
          segStart = i;
          continue;
        }
        i += 2;
        continue;
      }
      if (isRegex) {
        if (ch === '[' && !inClass) {
          inClass = true;
          i++;
          continue;
        }
        if (ch === ']' && inClass) {
          inClass = false;
          i++;
          continue;
        }
        if (ch === '/' && !inClass) {
          i++;
          while (i < n && /[a-z]/i.test(code[i])) i++;
          exprAllowed = false;
          lastWord = '';
          prevWasDot = false;
          return;
        }
      } else if (ch === quote) {
        i++;
        exprAllowed = false;
        lastWord = '';
        prevWasDot = false;
        return;
      }
      if (ch === '<' && (code.startsWith('<!--', i) || isCloseScriptAt(code, i))) {
        flushTo(i);
        out.push('\\x3c');
        i++;
        segStart = i;
        continue;
      }
      if (ch === '-' && code.startsWith('-->', i)) {
        flushTo(i);
        out.push('--\\x3e');
        i += 3;
        segStart = i;
        continue;
      }
      i++;
    }
  };

  const scanTemplateChunk = () => {
    while (i < n) {
      const ch = code[i];
      if (ch === '\\' && i + 1 < n) {
        if (
          code[i + 1] === '<' &&
          (code.startsWith('<!--', i + 1) || isCloseScriptAt(code, i + 1))
        ) {
          flushTo(i);
          out.push('\\x3c');
          i += 2;
          segStart = i;
          continue;
        }
        i += 2;
        continue;
      }
      if (ch === '`') {
        i++;
        exprAllowed = false;
        lastWord = '';
        prevWasDot = false;
        return;
      }
      if (ch === '$' && code[i + 1] === '{') {
        i += 2;
        tplBraceDepths.push(0);
        exprAllowed = true;
        lastWord = '';
        prevWasDot = false;
        return;
      }
      if (ch === '<' && (code.startsWith('<!--', i) || isCloseScriptAt(code, i))) {
        flushTo(i);
        out.push('\\x3c');
        i++;
        segStart = i;
        continue;
      }
      if (ch === '-' && code.startsWith('-->', i)) {
        flushTo(i);
        out.push('--\\x3e');
        i += 3;
        segStart = i;
        continue;
      }
      i++;
    }
  };

  while (i < n) {
    const ch = code[i];
    if (ch === '\n' || ch === '\r') {
      atLineStart = true;
      i++;
      continue;
    }
    if (ch === ' ' || ch === '\t' || ch === '\f' || ch === '\v') {
      i++;
      continue;
    }
    // Line comment
    if (ch === '/' && code[i + 1] === '/') {
      const start = i;
      i += 2;
      while (i < n && code[i] !== '\n' && code[i] !== '\r') i++;
      const slice = code.slice(start, i);
      if (/<\/script/i.test(slice) || slice.includes('<!--') || slice.includes('-->')) {
        flushTo(start);
        out.push(sanitizeCommentText(slice));
        segStart = i;
      }
      continue;
    }
    // Block comment
    if (ch === '/' && code[i + 1] === '*') {
      const start = i;
      i += 2;
      let sawNewline = false;
      while (i < n && !(code[i] === '*' && code[i + 1] === '/')) {
        if (code[i] === '\n' || code[i] === '\r') sawNewline = true;
        i++;
      }
      if (i < n) i += 2;
      if (sawNewline) atLineStart = true;
      const slice = code.slice(start, i);
      if (/<\/script/i.test(slice) || slice.includes('<!--') || slice.includes('-->')) {
        flushTo(start);
        out.push(sanitizeCommentText(slice));
        segStart = i;
      }
      continue;
    }
    // Single or double quoted string
    if (ch === '\'' || ch === '"') {
      atLineStart = false;
      i++;
      scanStringOrRegex(ch, false);
      continue;
    }
    // Template literal
    if (ch === '`') {
      atLineStart = false;
      i++;
      scanTemplateChunk();
      continue;
    }
    // Regex literal vs division operator
    if (ch === '/') {
      atLineStart = false;
      i++;
      if (exprAllowed) {
        scanStringOrRegex('/', true);
      } else {
        if (code[i] === '=') i++;
        exprAllowed = true;
        lastWord = '';
        prevWasDot = false;
      }
      continue;
    }
    // Code-level HTML script hazards: Annex-B <!-- / line-start --> comments, while(i-->0), x</script/
    if (ch === '<' && code.startsWith('<!--', i)) {
      const start = i;
      i += 4;
      while (i < n && code[i] !== '\n' && code[i] !== '\r') i++;
      flushTo(start);
      out.push('// ' + sanitizeCommentText(code.slice(start, i)));
      segStart = i;
      continue;
    }
    if (ch === '-' && code.startsWith('-->', i)) {
      const start = i;
      if (atLineStart) {
        i += 3;
        while (i < n && code[i] !== '\n' && code[i] !== '\r') i++;
        flushTo(start);
        out.push('// ' + sanitizeCommentText(code.slice(start, i)));
        segStart = i;
        continue;
      }
      flushTo(i);
      out.push('-- >');
      i += 3;
      segStart = i;
      atLineStart = false;
      exprAllowed = true;
      lastWord = '';
      prevWasDot = false;
      continue;
    }
    if (ch === '<' && isCloseScriptAt(code, i)) {
      flushTo(i);
      out.push('< ');
      i += 1;
      segStart = i;
      atLineStart = false;
      exprAllowed = true;
      lastWord = '';
      prevWasDot = false;
      continue;
    }
    atLineStart = false;
    // Identifiers & keywords
    if (isIdentStart(ch)) {
      const start = i;
      i++;
      while (i < n && isIdentPart(code[i])) i++;
      const word = code.slice(start, i);
      if (!prevWasDot && REGEX_PRECEDING_KEYWORDS.has(word)) {
        exprAllowed = true;
      } else {
        exprAllowed = false;
      }
      if (!prevWasDot && word === 'await' && lastWord === 'for') {
        lastWord = 'for';
      } else {
        lastWord = prevWasDot ? '' : word;
      }
      prevWasDot = false;
      continue;
    }
    // Numeric literal
    if ((ch >= '0' && ch <= '9') || (ch === '.' && i + 1 < n && code[i + 1] >= '0' && code[i + 1] <= '9')) {
      const isNonDec = ch === '0' && i + 1 < n && /[xXoObB]/.test(code[i + 1]);
      i++;
      while (i < n && /[0-9a-fA-FxXoObBn._]/.test(code[i])) {
        if (!isNonDec && (code[i] === 'e' || code[i] === 'E') && (code[i + 1] === '+' || code[i + 1] === '-')) {
          i += 2;
        } else {
          i++;
        }
      }
      exprAllowed = false;
      lastWord = '';
      prevWasDot = false;
      continue;
    }
    // Braces (handle template interpolation nesting)
    if (ch === '{') {
      if (tplBraceDepths.length > 0) tplBraceDepths[tplBraceDepths.length - 1]++;
      i++;
      exprAllowed = true;
      lastWord = '';
      prevWasDot = false;
      continue;
    }
    if (ch === '}') {
      i++;
      if (tplBraceDepths.length > 0) {
        if (tplBraceDepths[tplBraceDepths.length - 1] === 0) {
          tplBraceDepths.pop();
          scanTemplateChunk();
          continue;
        }
        tplBraceDepths[tplBraceDepths.length - 1]--;
      }
      exprAllowed = true;
      lastWord = '';
      prevWasDot = false;
      continue;
    }
    if (ch === '(') {
      parenStack.push(COND_PAREN_KEYWORDS.has(lastWord));
      i++;
      exprAllowed = true;
      lastWord = '';
      prevWasDot = false;
      continue;
    }
    if (ch === ')') {
      const wasCond = parenStack.length > 0 ? parenStack.pop() : false;
      i++;
      exprAllowed = Boolean(wasCond);
      lastWord = '';
      prevWasDot = false;
      continue;
    }
    if (ch === ']') {
      i++;
      exprAllowed = false;
      lastWord = '';
      prevWasDot = false;
      continue;
    }
    if ((ch === '+' && code[i + 1] === '+') || (ch === '-' && code[i + 1] === '-')) {
      i += 2;
      exprAllowed = false;
      lastWord = '';
      prevWasDot = false;
      continue;
    }
    if (ch === '.') {
      i++;
      exprAllowed = false;
      lastWord = '';
      prevWasDot = true;
      continue;
    }
    // Any other operator/punctuator ([ , ; : ? = ! & | ^ ~ + - * % < >)
    i++;
    exprAllowed = true;
    lastWord = '';
    prevWasDot = false;
  }

  flushTo(n);
  return out.join('');
}

async function main() {
  const args = process.argv.slice(2);
  let modelPath = null, outPath = null, title = 'Avatar Review';
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '-h' || a === '--help') {
      console.log(USAGE);
      process.exit(0);
    } else if (a === '--title') {
      if (i + 1 >= args.length) {
        console.error(`Error: --title requires a value\n${USAGE}`);
        process.exit(2);
      }
      const val = args[++i];
      if (!val || val.startsWith('-')) {
        console.error(`Error: --title requires a non-flag value (got "${val}")\n${USAGE}`);
        process.exit(2);
      }
      title = val;
    } else if (a.startsWith('-')) {
      console.error(`Error: Unknown option "${a}"\n${USAGE}`);
      process.exit(2);
    } else if (!modelPath) {
      modelPath = a;
    } else if (!outPath) {
      outPath = a;
    } else {
      console.error(`Error: Unexpected positional argument "${a}"\n${USAGE}`);
      process.exit(2);
    }
  }
  if (!modelPath || !outPath) {
    console.error(USAGE);
    process.exit(2);
  }

  const resolvedModel = path.resolve(modelPath);
  const resolvedOut = path.resolve(outPath);
  if (!/^\.html?$/i.test(path.extname(resolvedOut)) || resolvedOut === resolvedModel) {
    throw new Error('HTML destination must be a separate .html or .htm file');
  }
  let modelStat;
  try {
    modelStat = await stat(resolvedModel, { bigint: true });
  } catch (err) {
    console.error(`Error: Cannot access input model "${displayPath(modelPath)}": ${diagnostic(err)}`);
    process.exit(1);
  }
  if (!modelStat.isFile()) {
    console.error(`Error: Input model path is not a regular file: "${displayPath(modelPath)}"`);
    process.exit(1);
  }
  if (modelStat.size === 0n) {
    console.error(`Error: Input model file is empty (0 bytes): "${displayPath(modelPath)}"`);
    process.exit(1);
  }
  if (modelStat.size >= MAX_MODEL_BYTES) {
    const mib = (Number(modelStat.size) / (1024 * 1024)).toFixed(1);
    console.error(`Error: Input model "${displayPath(modelPath)}" is ${mib} MiB (>= 350 MiB safe V8 string limit for single-file HTML embedding).`);
    process.exit(1);
  }

  const destination = await stat(resolvedOut, { bigint: true }).catch(err => {
    if (err.code !== 'ENOENT') throw err;
  });
  if (destination && destination.dev === modelStat.dev && destination.ino === modelStat.ino) {
    throw new Error('HTML destination refers to the input model');
  }

  const { build } = await import('esbuild');
  const base = new URL('./', import.meta.url);
  const bundle = await build({
    entryPoints: [fileURLToPath(new URL('preview.mjs', base))],
    platform: 'browser',
    format: 'iife',
    bundle: true,
    minify: true,
    legalComments: 'inline',
    write: false
  });
  const template = await readFile(new URL('preview.html', base), 'utf8');
  const model = await readFile(resolvedModel);
  const notices = [];
  for (const pkg of ['three', '@pixiv/three-vrm', '@pixiv/three-vrm-core', '@pixiv/three-vrm-materials-mtoon']) {
    try {
      const license = await readFile(new URL('node_modules/' + pkg + '/LICENSE', base), 'utf8');
      notices.push(`--- ${pkg} ---\n${license.trim()}`);
    } catch { /* optional */ }
  }
  const noticeHeader = notices.length
    ? '/*\n' + notices.join('\n').replaceAll('*/', '* /').replace(/<!--/g, '<! --').replace(/-->/g, '-- >') + '\n*/\n'
    : '';
  const bundledCode = bundle.outputFiles[0].text.replace(
    /\/\*![\s\S]*?\*\//g,
    c => c.replace(/<!--/g, '<! --').replace(/-->/g, '-- >')
  );
  const script = noticeHeader + bundledCode;
  const safeTitle = title.replace(/[<>&"']/g, c => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', '"': '&quot;', "'": '&#39;' }[c]));
  const safeScript = escapeInlineScript(script);
  const safeB64 = model.toString('base64');
  const replacements = {
    __TITLE__: safeTitle,
    __VIEWER_CODE__: safeScript,
    __VRM_BYTES__: safeB64,
  };
  const viewer = template.replace(/__TITLE__|__VIEWER_CODE__|__VRM_BYTES__/g, key => replacements[key]);

  fs.mkdirSync(path.dirname(resolvedOut), { recursive: true });
  // Never truncate a previous export (or a linked model) while building the replacement.
  const temp = resolvedOut + '.' + randomUUID() + '.tmp';
  try {
    await writeFile(temp, viewer, { flag: 'wx' });
    await rename(temp, resolvedOut);
  } catch (err) {
    if (err.code !== 'EEXIST') await unlink(temp).catch(() => {});
    throw err;
  }
  console.log(`Built offline preview: ${displayPath(outPath)} (${(viewer.length / (1024 * 1024)).toFixed(2)} MiB)`);
}

const isEntrypoint = (() => {
  if (!process.argv[1]) return false;
  try {
    return fs.realpathSync(path.resolve(process.argv[1])) === fs.realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
})();

if (isEntrypoint) {
  main().catch(err => {
    console.error(diagnostic(err));
    process.exit(1);
  });
}
