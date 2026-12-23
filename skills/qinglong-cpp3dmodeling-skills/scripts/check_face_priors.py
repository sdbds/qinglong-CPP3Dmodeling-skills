"""Stage 3A: freeze a reference trace, then test a neutral, hairless GLB against it."""
import argparse
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from qa_lib.gltf_io import load_glb
from qa_lib.reports import diagnostic, report_path
from qa_lib.cv.face_priors import BANDS, CX, CY, SIDES, SIZE, SPAN, compare, make_target, measure_eye, project_model

REF, MODEL = '#b9184b', '#00796f'


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')


def text(draw,at,value,color='#292532',size=19):
    try:
        font=ImageFont.truetype('DejaVuSans.ttf',size)
    except OSError:
        try:
            font=ImageFont.truetype('arial.ttf',size)
        except OSError:
            font=ImageFont.load_default()
    draw.text(at,value,font=font,fill=color)


def stroke(img,mask,color):
    src=Image.fromarray(mask.astype('uint8')*255)
    edge=np.asarray(src.filter(ImageFilter.MaxFilter(3)))!=np.asarray(src.filter(ImageFilter.MinFilter(3)))
    img.paste(color,(0,0,SIZE,SIZE),Image.fromarray(edge))


def plate(photo, target, model=None, report=None):
    x,y=target['chin']
    k=target['scale']
    base=photo.convert('RGBA').transform((SIZE,SIZE),Image.Transform.AFFINE,
        (1/k,0,x-CX/k,0,1/k,y-CY/k),resample=Image.Resampling.BILINEAR)
    src=Image.new('RGB',(SIZE,SIZE),'white')
    src.paste(base,mask=base.getchannel('A'))
    def mark(panel,face,color,show_occluded=True):
        d=ImageDraw.Draw(panel)
        for side in SIDES:
            eye=face[side]
            if eye is None:
                if show_occluded:
                    text(d,(35 if side=='viewer_left' else CX+20,104),side.upper()+': OCCLUDED',REF)
                continue
            stroke(panel,eye['mask'],color)
            d.line([tuple(p) for p in eye['lash']],color,3)
            for px,py in eye['lash']:
                d.ellipse((px-5,py-5,px+5,py+5),color,'white',1)
        for name in BANDS:
            if face.get(name) is None or name not in target.get('rows', {}):
                continue
            a,b=face[name]
            row=target['rows'][name]
            d.line((a,row,b,row),color,2)
            for col in (a,b):
                d.line((col,row-10,col,row+10),color,4)
        d.line((CX-8,CY,CX+8,CY),color,2)
    mark(src,target,REF)
    if model is None:
        return src
    ren=Image.new('RGB',(SIZE,SIZE),'#fafafa')
    ren.paste('#ffe1dd',(0,0,SIZE,SIZE),Image.fromarray(model['skin']))
    for side in SIDES:
        if model.get(side) is not None:
            ren.paste('white',(0,0,SIZE,SIZE),Image.fromarray(model[side]['mask']))
    ren.paste('#252231',(0,0,SIZE,SIZE),Image.fromarray(model['ink']))
    mark(ren,model,MODEL)
    both=Image.new('RGB',(SIZE,SIZE),'white')
    mark(both,target,REF)
    mark(both,model,MODEL,show_occluded=False)
    out=Image.new('RGB',(1920,842),'white')
    d=ImageDraw.Draw(out)
    for i,(label,frame,color) in enumerate([('REFERENCE',src,REF),('BARE HEAD / FRONT',ren,MODEL),
                                         ('CHIN-LOCKED OVERLAY',both,'#292532')]):
        text(d,(i*640+14,12),label,color,25)
        out.paste(frame.crop((0,90,SIZE,898)).resize((640,505),Image.Resampling.LANCZOS),(i*640,54))
    text(d,(14,573),'STAGE 3A: '+report['status']+'    |    model - reference, degrees    |    down toward temple = positive',size=23)
    for i,side in enumerate(SIDES):
        e=report['eyes'][side]
        if e.get('status')=='OCCLUDED':
            text(d,(14,627+i*48),side.upper()+'   Occluded reference. No eye correction; request a clear view.',REF)
            continue
        line='  '.join(f'{name}: {e[name+"_deg"]:+.1f}' for name in ('upper','lower','axis','lash'))
        text(d,(14,627+i*48),side.upper()+'   '+line)
        text(d,(930,627+i*48),f'IoU {e["locked_iou"]:.3f}  centered {e["centered_iou"]:.3f}   correct (out,down): {e["correct_out_px"]:+.1f}, {e["correct_down_px"]:+.1f} px')
    if report['width_delta']:
        text(d,(14,730),'Width change:   '+'    '.join(f'{name} {v:+.1%}' for name,v in report['width_delta'].items()))
    else:
        text(d,(14,730),'Width change:   OCCLUDED',REF)
    text(d,(14,775),'Reference',REF)
    text(d,(180,775),'Model',MODEL)
    text(d,(310,775),'Centered IoU is diagnostic only: translation, no rotation or resizing.')
    return out


def run(args):
    out=args.out_dir
    report_file=out/'face_priors_report.json'
    targets=out/'face_targets.json'
    try:
        out.mkdir(parents=True,exist_ok=True)
        anchors_doc=json.loads(args.anchors.read_text('utf-8-sig'))
        views=anchors_doc.get('views') if isinstance(anchors_doc,dict) else None
        front=None
        if isinstance(views,dict):
            for key in ('head_front','front'):
                if isinstance(views.get(key),dict):
                    front=views[key]
                    break
        if front is None:
            raise ValueError('face_anchors.json missing views.head_front (or views.front)')
        anatomy=json.loads(args.anatomy.read_text('utf-8-sig'))
        if not isinstance(anatomy,dict):
            raise ValueError('anatomy.json root must be an object')
        raw_hh=anatomy['head_height_crown_to_chin_m']
        if isinstance(raw_hh,bool) or not isinstance(raw_hh,(int,float)):
            raise ValueError('Expected a positive crown-to-chin height in meters')
        hh=float(raw_hh)
        if not np.isfinite(hh) or hh<=0:
            raise ValueError('Expected a positive crown-to-chin height in meters')
        signature={
            'reference':sha(args.reference),
            'anchors':sha(args.anchors),
            'head_height_crown_to_chin_m':round(hh,6),
        }
        with Image.open(args.reference) as im:
            photo=im.convert('RGBA')
        target=make_target(front,photo.size)
        if args.prepare:
            goals={'inputs':signature,'mm_per_px':hh*1000/SPAN,'occlusions':target['occlusions']}
            for side in SIDES:
                if side in target['occlusions']:
                    goals[side]={'status':'OCCLUDED'}
                    continue
                m=measure_eye(target[side])
                goals[side]=dict(m,width_mm=m['width']*goals['mm_per_px'],height_mm=m['height']*goals['mm_per_px'],
                    above_chin_mm=(CY-m['center'][1])*goals['mm_per_px'],
                    from_midline_mm=abs(CX-m['center'][0])*goals['mm_per_px'])
            for key in BANDS:
                if target.get(key) is not None:
                    goals[key+'_width_mm']=float(np.ptp(target[key]))*goals['mm_per_px']
            plate(photo,target).save(out/'face_targets.png')
            save(targets,goals)
            result=dict(status='REVIEW',phase='reference',inputs=signature,failures=[],
                        warnings=['Reference only. Inspect contours and check the bare GLB before hair.'] +
                                 ['Occluded: '+k for k in target['occlusions']])
        else:
            targets_doc=json.loads(targets.read_text('utf-8-sig'))
            if not isinstance(targets_doc,dict) or targets_doc.get('inputs')!=signature:
                raise ValueError('Source or calibration changed: review and prepare the priors again')
            chin=float(anatomy['head_params_mm']['chinY'])
            digest=sha(args.model)
            model=project_model(*load_glb(args.model),hh,chin,target)
            if digest!=sha(args.model):
                raise ValueError('Model was modified during projection')
            result=compare(target,model)
            result.update(phase='bare_head',inputs=signature,metrics={'file':args.model.name,'sha256':digest},
                          frame={'span_px':SPAN,'chin':[CX,CY],'head_height_m':hh})
            plate(photo,target,model,result).save(out/'face_prior_overlay.png')
    except (
        OSError,ValueError,KeyError,IndexError,TypeError,AttributeError,OverflowError,
        zlib.error,EOFError,struct.error,SyntaxError,Image.DecompressionBombError,
    ) as exc:
        result=dict(status='ERROR',phase='input',failures=[diagnostic(exc)],warnings=[])
    try:
        save(report_file,result)
    except OSError:
        pass
    print('Stage 3A:',result['status'],report_path(report_file))
    for msg in result['failures']+result['warnings']:
        print(msg)
    if result['status']=='ERROR':
        return 2
    return 0 if args.prepare or result['status']=='PASS' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--model',type=Path)
    parser.add_argument('--anchors',type=Path,default=Path('config/face_anchors.json'))
    parser.add_argument('--anatomy',type=Path,default=Path('config/anatomy.json'))
    parser.add_argument('--reference',type=Path,default=Path('views/head_front.png'))
    parser.add_argument('--out-dir',type=Path,default=Path('build/qa/stage3/face_priors'))
    sys.exit(run(parser.parse_args()))
