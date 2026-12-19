import path from 'node:path';

// Resolve files normally for I/O. Only publish paths relative to the avatar workspace.
export function displayPath(file) {
  if (!file) return file;
  if (process.platform !== 'win32' && path.win32.isAbsolute(file) && !path.isAbsolute(file))
    return path.win32.basename(file);
  const relative = path.relative(process.cwd(), file);
  if (path.isAbsolute(relative) || relative === '..' || relative.startsWith('..' + path.sep))
    return path.basename(file);
  return relative.split(path.sep).join('/') || '.';
}

export function diagnostic(error) {
  if (error?.path) return (error.code || 'File error') + ': ' + displayPath(error.path);
  // Browser launch diagnostics may include a command line and a temporary profile.
  const first = String(error?.message ?? error).split(/\r?\n/, 1)[0];
  return first.replace(/(^|[\s"'(=])(?:file:\/\/\/|[a-z]:[\\/]|\\\\|\/(?=[^\s/]))[^"'\n]*/gi,
    (_, prefix) => prefix + '[local path]');
}
