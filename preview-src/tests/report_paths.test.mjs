import assert from 'node:assert/strict';
import path from 'node:path';
import test from 'node:test';
import { diagnostic, displayPath } from '../../skills/qinglong-cpp3dmodeling-skills/scripts/report_paths.mjs';

test('QA only publishes workspace-relative paths or external filenames', () => {
  const local = path.resolve('build', 'qa', 'validator.json');
  const external = path.resolve('..', 'private folder', 'model.vrm');
  assert.equal(displayPath(local), 'build/qa/validator.json');
  assert.equal(displayPath(external), 'model.vrm');
  assert.equal(diagnostic({ code: 'ENOENT', path: external }), 'ENOENT: model.vrm');
  assert.equal(diagnostic(new Error('Not found: "' + external + '"')), 'Not found: "[local path]"');
  assert.equal(diagnostic('launch failed: ' + external + '\n' + local), 'launch failed: [local path]');
  assert.equal(diagnostic('bad UV / texture pair'), 'bad UV / texture pair');
});
