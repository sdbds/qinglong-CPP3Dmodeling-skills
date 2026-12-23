import { language, t, wordSpace } from './i18n.mjs';
// Read-only playback vocabulary. These labels describe measurements, never set thresholds.
export const presets = {
  priors: ['裸脸轮廓先验', '结构', '头发建模前，锁定下巴和中线，逐眼检查眼裂、上下眼睑、睫尾倾角以及下颌与脸颊宽度。'],
  intake: ['人体比例', '设定', '查看身高、头身比例及左右关节的位置。此阶段展示定位标记，不是已绑定的角色。'],
  views: ['多视图对齐', '参考', '观察同一个人在正面、侧面和背面时，眼睛、肩线和脚底的高度是否一致。'],
  face: ['面部相似度', '外观', '将渲染图与参考图放在一起，观察眼睛、睫毛、脸型和侧脸轮廓。'],
  body: ['身体相似度', '外观', '对比头发、衣服各区域的颜色分布、轮廓和装饰位置。'],
  texture: ['材质细节', '外观', '检查领口、袖口、衣褶、图案和鞋带等小细节有没有丢失或移位。'],
  silhouette: ['外形轮廓', '外观', '比较各角度的外边缘，观察哪里比原图更宽、更窄或发生偏移。'],
  audit: ['模型结构', '结构', '检查网格连接、材质、骨骼和导出数据，核对模型是否符合当前阶段的要求。'],
  pbr: ['PBR 结构', '结构', '检查通用光照材质版本的网格、贴图和导出结构。'],
  topology: ['网格拓扑', '结构', '查看表面网格是否完整，哪里可能有细长面或过于密集的连接。'],
  geometry: ['几何一致性', '结构', '对照基准版本，核对需要保持不变的模型部件。'],
  clearance: ['穿模与间距', '结构', '查看衣服与身体之间的间距及静止时的交叉情况。没有位置记录时只展示报告数字。'],
  validator: ['文件规范', '结构', '查看模型文件能否按标准读取，有没有损坏的数据或引用。'],
  verify: ['多角度渲染', '画面', '查看不同角度下的实测画面，检查渲染时有没有错误或空白帧。'],
  viewer: ['预览适配', '画面', '对比桌面和手机的预览截图，观察人物是否完整、控件是否遮挡。'],
  hair: ['头发分区', '画面', '分开查看前发、侧发、后发和头顶结构。只展示模型实际具备的分区。'],
  clay: ['白模与线框', '画面', '从不同方向观察未着色的模型，再看表面线条是否顺畅。'],
  stage4: ['多视角与灯光', '画面', '从正面、侧面和背后照亮角色，观察衣服和面部的明暗变化。'],
  rig: ['骨骼与蒙皮', '动作', '骨架带动皮肤和服装变形。观察抬手、弯腰时有没有拉长、塌陷或穿透。'],
  expressions: ['表情与视线', '动作', '检查表情能否逐渐变化，笑脸与眨眼等组合是否相互干扰。'],
  motion: ['动作测试', '动作', '逐帧查看动作采样，留意脚底打滑、关节变形和头发的惯性。'],
  preservation: ['修改保护', '版本', '查看原报告记录的版本差异，确认哪些原本应保留的部分发生了改变。']
};

export const directions = { front: '正面', left: '左侧', right: '右侧', back: '背面' };
export function viewName(view) {
  const [area, side] = view.split('_');
  return (area === 'head' ? t('头部') : t('全身')) + (language==='en'?' · ':wordSpace()) + t(directions[side]);
}

const regions = {
  Upper_Lash_Shape: '上睫毛轮廓', Eyes_Brows_Feature: '眼睛与眉毛', Eye_Lash_Iris_Shape: '眼线与虹膜',
  Side_Eye_Height: '侧面眼睛高度', Nose_Lips_Chin_Profile: '鼻唇与下巴', Headwear_Coverage: '头饰覆盖',
  Upper_Back: '后发上部', Mid_Back: '后发中部', Lower_Back: '后发下部',
  Upper_Neck_Chest: '领口与胸前', Arms_Sleeves: '手臂与袖口', Mid_Torso_Waist: '衣身与腰部',
  Hips_Upper_Bottoms: '腰胯与下装', Thighs_Mid_Legs: '大腿', Calves_Lower_Legs: '小腿', Footwear: '鞋履',
  Crown: '头顶', Forehead_Bangs: '额头与刘海', Eyes_Cheeks: '眼周与脸颊', Jaw_Chin: '下颌',
  Neck_LowerHair: '颈部与发梢', Head: '头部', Collar_Shoulders: '衣领与肩部'
};

const explanations = [
  [/upper lash silhouette/i, '上睫毛的弧度、粗细或眼尾形状与参考图不一致。'],
  [/eye\/lash\/iris/i, '眼睛、睫毛和虹膜的重叠程度与目标有差距。'],
  [/headwear silhouette/i, '头饰的大小、倾角或位置与参考图不一致。'],
  [/visible eye height/i, '眼睛从侧面看到的开合高度与参考图不一致。'],
  [/profile curve shape/i, '鼻尖、嘴唇或下巴的侧面曲线偏离了参考图。'],
  [/silhouette|edge error/i, '模型的外边缘与参考轮廓没有对齐。'],
  [/Detail_Density_Ratio/i, '衣物表面的纹路和褶皱密度有差异。'],
  [/AreaRatio/i, '局部装饰颜色占据的面积与参考图不一致。'],
  [/misplaced vivid/i, '高对比的饰边或配色位置与参考图不同。'],
  [/Local_SSIM|Motif_SSIM/i, '局部的图案结构或明暗层次与参考图不一致。'],
  [/HF_Edge_Recall|Pattern_Edge_NCC/i, '细小边线有缺失或偏移，例如缝线、饰边或衣褶。'],
  [/Value_Layout/i, '大块明暗区域的位置与参考图不一致。'],
  [/ΔCab|ΔE|_dE/i, '此处的色调或明暗与参考图有偏差。'],
  [/T1_STAR_POLE/i, '过多网格线汇聚在同一点，变形时可能出现尖角。'],
  [/T3_LASH_SLIVERS/i, '眉毛或睫毛的网格过于细长。'],
  [/sternum midline/i, '胸前两侧网格在中线附近的间距不足。'],
  [/flat neutral.*normal map|normal map.*flat neutral/i, '这张凹凸贴图几乎没有起伏，细密纹理可能不明显。'],
  [/ISOTROPY/i, '部分网格拉得较长，弯曲时可能出现不均匀的褶皱。'],
  [/Polycount/i, '三角面的数量超过建议范围，可能影响运行流畅度。'],
  [/Primitives above/i, '分开绘制的部件较多，可能增加渲染开销。'],
  [/UV atlas fill/i, '部分贴图的空白区域较多。'],
  [/Missing .*humanoid bones/i, '角色缺少动作需要的人体骨骼。'],
  [/override check/i, '叠加表情时，原本应受到限制的表情仍可能影响画面。'],
  [/VRMA.*(?:0|missing)/i, '动作文件中没有检测到可播放的动作数据。'],
  [/blank frame|blank tile/i, '测试中出现空白画面。'],
  [/context lost/i, '绘制画面时图形设备暂时断开。'],
  [/Preserved mesh weights|inverseBindMatrices/i, '蒙皮权重或绑定关系发生了变化，骨骼可能带动不同区域。'],
  [/Skeleton|humanBones/i, '骨骼名称、位置或层级发生了变化。'],
  [/Preserved mesh geometry/i, '需要保护的模型表面发生了变化。'],
  [/material.*changed/i, '原本需要保留的材质发生了变化。'],
  [/SpringBone.*changed/i, '头发或服装的物理设置发生了变化。'],
  [/expressions.*changed/i, '表情或视线设置发生了变化。']
];

export function explainIssue(raw) {
  const original = typeof raw === 'string' ? raw : String(raw?.message ?? JSON.stringify(raw));
  const prior=original.match(/^\[(viewer_left|viewer_right|jaw|lower_cheek)\] (\w+) ([-+.\d%]+) \(limit ([-+.\d%]+)\)$/);
  if(prior) {
    const region={viewer_left:'左眼',viewer_right:'右眼',jaw:'下颌',lower_cheek:'下脸颊'}[prior[1]];
    const metric={width:'比例偏差',upper_deg:'上睑倾角',lower_deg:'下睑倾角',axis_deg:'眼裂轴',
      lash_deg:'睫尾倾角',lash_tip_px:'睫尾位置',width_ratio:'眼裂宽度',height_ratio:'眼裂高度',
      center_px:'眼裂中心',locked_iou:'实际叠合',centered_iou:'平移叠合'}[prior[2]];
    const unit=prior[2].endsWith('_deg')?'°':prior[2].endsWith('_px')?' px':'';
    return {original,label:t(region)+' · '+t(metric || prior[2]),
      description:prior[3]+unit+' · '+t('限制')+' '+prior[4]+unit};
  }
  if(original.startsWith('Occluded: ')) return {original,label:t('裸脸轮廓先验'),description:t('轮廓被遮挡，请人工核对。')};
  if(original.startsWith('Reference only.')) return {original,label:t('原画轮廓标注'),description:t('仅完成原画标注，尚未检查裸脸模型。')};
  const view = original.match(/\b(?:head|body)_(?:front|left|right|back)\b/)?.[0];
  const region = original.match(/\[([^:\]]+)\]/)?.[1];
  const label = [view && viewName(view), Object.hasOwn(regions, region) ? t(regions[region]) : region].filter(Boolean).join(' · ');
  const text = t(explanations.find(([pattern]) => pattern.test(original))?.[1]);
  const iou = original.match(/IoU\s*=?\s*([\d.]+)\s*\(?<\s*([\d.]+)/i);
  const comparison = original.match(/-?\d+(?:\.\d+)?\s*(?:mm|px|%)?\s*[<>]\s*-?\d+(?:\.\d+)?\s*(?:mm|px|%)?/);
  const ratio = original.match(/([\d.]+)x outside \[([\d.]+),\s*([\d.]+)\]/);
  const profile = original.match(/mean=([\d.]+) mm \/ p95=([\d.]+) mm \(limits: ([\d.]+) \/ ([\d.]+) mm\)/);
  const percent = value => Number((Number(value) * 100).toFixed(3)) + '%';
  let measurement = '';
  if (iou) measurement = t('重合度 ') + percent(iou[1]) + (iou[0].includes('(') ? t('，对照值 ') : t('，最低要求 ')) + percent(iou[2]) + t('。');
  else if (ratio) measurement = t('高度为参考的 ') + ratio[1] + t(' 倍，要求 ') + ratio[2] + t(' 至 ') + ratio[3] + t(' 倍。');
  else if (profile) measurement = t('平均偏差 ') + profile[1] + t(' mm，上限 ') + profile[3] + t(' mm。95 分位 ') + profile[2] + t(' mm，上限 ') + profile[4] + t(' mm。');
  else if (comparison && text) measurement = t('报告数值：') + comparison[0].trim() + t('。');
  const detail = [text,measurement].filter(Boolean).join(wordSpace()).trim();
  return { original, view, label: label || t('检查记录'), description: detail || original };
}

export const expressionKeys = [
  'neutral', 'blink@0.25', 'blink@0.5', 'blink@0.75', 'blink@1.0', 'blink@1.0(45)', 'blink_smile', 'blink_smile_L', 'blink_smile_R',
  'happy@0.5', 'happy@1.0', 'happy@1.0(-45)', 'happy_eye', 'happy_mouth',
  ...['angry', 'sad', 'relaxed', 'surprised'].flatMap(name => [name, name + '_eye', name + '_mouth']),
  'brow_happy', 'brow_angry', 'brow_sad', 'brow_relaxed', 'brow_surprised',
  'aa', 'ih', 'ou', 'ee', 'oh', 'aa(45)', 'blinkLeft', 'blinkRight', 'lookUp', 'lookDown', 'lookLeft', 'lookRight',
  'happy+blink', 'happy+lookLeft', 'surprised+aa'
];

const expressionNames = {
  neutral: '自然表情', blink: '眨眼', blink_smile: '笑眼', blink_smile_L: '左眼笑', blink_smile_R: '右眼笑',
  happy: '开心', angry: '生气', sad: '难过', relaxed: '放松', surprised: '惊讶',
  aa: '啊', ih: '衣', ou: '乌', ee: '诶', oh: '哦', blinkLeft: '左眼眨眼', blinkRight: '右眼眨眼',
  lookUp: '向上看', lookDown: '向下看', lookLeft: '向左看', lookRight: '向右看'
};
export function expressionName(key) {
  return key.split('+').map(part => {
    const name = part.replace(/@.*|\(.*|^brow_|_(?:eye|mouth)$/g, '');
    const detail = part.startsWith('brow_') ? t('眉形') : part.endsWith('_eye') ? t('眼部') : part.endsWith('_mouth') ? t('嘴部') : '';
    const weight = part.includes('@0.25') ? ' 25%' : part.includes('@0.5') ? ' 50%' : part.includes('@0.75') ? ' 75%' : part.includes('@1.0') ? ' 100%' : '';
    const angle = part.includes('(') ? t(' 侧视') : '';
    return (t(expressionNames[name]) || name) + detail + weight + angle;
  }).join(' + ');
}

const obliqueFaceTiles = ['正俯 35°', '左斜俯 35°', '右斜俯 35°', '高左斜俯 45°', '高右斜俯 45°', '宽斜俯 35°'];

// verify_avatar.mjs renderGrid fills each sheet from the top left in this order.
export const sheets = {
  clay: ['stage3_clay_wireframe.png', 4, ['正面白模', '侧面白模', '背面白模', '斜视白模', '正面线框', '侧面线框', '面部白模', '面部线框']],
  clayOblique: ['stage3_oblique_face.png', 3, obliqueFaceTiles],
  strip: ['strip_bare_body.png', 4, ['正面体型', '侧面体型', '背面体型', '脚部']],
  ortho: ['stage4_ortho_turnaround.png', 4, ['正面', '侧面', '背面', '另一侧']],
  perspective: ['stage4_perspective_angles.png', 4, ['正面', '斜视', '反向斜视', '背面', '俯视', '仰视', '面部', '鞋履']],
  oblique: ['stage4_oblique_face.png', 3, obliqueFaceTiles],
  light: ['stage4_dynamic_3light.png', 3, ['正面光', '侧面光', '轮廓光', '面部正面光', '面部侧面光', '面部轮廓光']],
  garment: ['stage4_garment_closeups.png', 3, ['胸前', '腰部', '袖口', '背部', '腿部', '鞋履']],
  rig: ['stage5_rig_stress.png', 4, ['站姿', '抬手与屈肘', '坐姿', '扭腰与转头', '握拳', '坐姿体型', '左右摆动', '前后摆动']],
  expressions: ['stage6_expressions_sheet.png', 7, expressionKeys.map(expressionName)],
  motion: ['stage7_motion_sheet.png', 3, Array.from({ length: 6 }, (_, i) => '动作采样 ' + (i + 1) + '/6')]
};

export const poses = {
  arms: ['双臂上举', '观察肩膀和腋下的衣料是否跟随手臂。'],
  elbows: ['弯曲手肘', '查看手肘内侧有没有挤压或塌陷。'],
  sit: ['坐姿', '观察腰部、胯部与膝盖能否自然弯曲。'],
  twist: ['扭转身体', '观察衣服和腰背是否同步转动。'],
  head: ['左右转头', '观察下巴和颈部的连接是否自然。'],
  fist: ['握拳', '观察手指能否逐节弯曲。'],
  sway: ['身体摆动', '观察头发与衣物在身体摆动后的惯性。']
};
