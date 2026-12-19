import test from 'node:test';
import assert from 'node:assert/strict';
import { preferred, setLanguage, t } from '../i18n.mjs';
import messages from '../messages.json' with {type:'json'};
import { viewName } from '../qa_presets.mjs';
import { buildQA } from '../qa_reader.mjs';

test('browser preference order, regional variants, safe fallback',()=>{
  assert.equal(preferred(['zh-Hant-TW','ja']),'zh');
  assert.equal(preferred(['fr-FR','ja-JP','en-US']),'ja');
  assert.equal(preferred(['en_GB']),'en');
  assert.equal(preferred(['fr','ko-KR','en']),'ko');
  assert.equal(preferred(['KO_kr']),'ko');
  assert.equal(preferred(['fr-FR']),'en');
  assert.equal(preferred([]),'en');
});
test('Korean catalog covers the whole viewer and keeps raw project text',()=>{
  setLanguage('ko');
  try{
    for (const [key, row] of Object.entries(messages)) {
      assert.equal(row.length,3,key);
      assert.equal(t(key),row[2],key);
      assert.ok(t(key).trim(),key);
      assert.doesNotMatch(t(key),/[\p{Script=Han}\p{Script=Katakana}\p{Script=Hiragana}]/u,key);
    }
    assert.equal(viewName('head_left'),'머리 왼쪽');
    assert.equal(t('私有项目/front.vrm'),'私有项目/front.vrm');
  }finally{setLanguage('zh')}
});
test('real prior evidence, issue links, and unchanged source across locales',()=>{
  const file='face_priors/face_priors_report.json';
  const issue='[viewer_left] upper_deg -11.6900 (limit 6)';
  const reports=[{path:file,data:{phase:'bare_head',status:'FAIL',failures:[issue]}}];
  const images=['face_targets','face_prior_overlay'].map(key=>({path:'face_priors/'+key+'.png',url:key}));
  for(const lang of ['ja','en','ko','zh']){
    setLanguage(lang);
    const prior=buildQA({stage:3,images},reports).items[0];
    assert.equal(prior.status,'fail');
    assert.equal(prior.title,({zh:'裸脸轮廓先验',ja:'素顔の輪郭',en:'Bare face contours',ko:'얼굴 윤곽 사전 검사'})[lang]);
    assert.equal(prior.issues[0].original,issue);
    assert.equal(prior.steps[prior.issues[0].stepIndex].url,'face_prior_overlay');
    assert.match(prior.issues[0].description,/-11\.6900/);
  }
  reports[0].data={status:'REVIEW',phase:'reference'};
  const prior=buildQA({stage:3,images},reports).items[0];
  assert.equal(prior.status,'manual');
  assert.equal(prior.steps.length,1);
});
for(const lang of ['en','ko']) test(lang+' preset labels and explanations cover stages 1-8 without mutating report data',()=>{
  setLanguage(lang);
  try {
    for(let stage=1;stage<=8;stage++){
      const sheets=['stage6_expressions_sheet.png','stage5_rig_stress.png','stage7_motion_sheet.png'];
      const images=sheets.map(path=>({path,url:path}));
      const reports=[{path:'verify_report.json',data:{ok:true,files:sheets,hasVrm:true,modes:['rig','stage4','expressions','motion']}}];
      const snapshot=JSON.stringify(reports);
      assert.doesNotMatch(JSON.stringify(buildQA({stage,images},reports)),/\p{Script=Han}/u);
      assert.equal(JSON.stringify(reports),snapshot);
    }
  } finally {setLanguage('zh')}
});
