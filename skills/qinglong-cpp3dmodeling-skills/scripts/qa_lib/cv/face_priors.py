"""Pre-hair contour priors on one chin-locked, front orthographic plane."""
import math
import numpy as np
from PIL import Image, ImageDraw
from ..gltf_io import compute_scene_transforms, read_accessor, extract_triangles
from .image_ops import label_components, largest_component

SIZE, SPAN = 1024, 640
CX, CY = SIZE // 2, 840
SIDES = ('viewer_left', 'viewer_right')
BANDS = ('jaw', 'lower_cheek')
# Studio defaults for Stage 3A only. No post-hair gate consumes these limits.
LIMITS = dict(upper_deg=6, lower_deg=6, axis_deg=4, lash_deg=7, lash_tip_px=.025*SPAN,
              width_ratio=.10, height_ratio=.10, band_ratio=.08, center_px=.015*SPAN,
              centered_iou=.80, locked_iou=.72)


def sign(side):
    return -1 if side == SIDES[0] else 1


def line_angle(points, side):
    (x0,y0),(x1,y1) = points
    dx = (x1-x0)*sign(side)
    if dx <= 0:
        raise ValueError(f'{side}: trace from nose toward temple')
    return math.degrees(math.atan2(y1-y0, dx))


def make_target(front, size):
    """Register from the approved source, before a model exists. Never fit on the eyes."""
    def points(value, n=1):
        p = np.asarray(value, dtype=float)
        if p.shape != (n,2) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
            raise ValueError('Expected normalized [x,y] points in the approved front view')
        return p*np.array(size)
    chin, crown = points([front.get('chin_xy'),front.get('crown_xy')],2)
    if chin[1]-crown[1] < 48:
        raise ValueError('Invalid or too small crown-to-chin span')
    scale = SPAN/(chin[1]-crown[1])
    def trace(value,n=2):
        p = (points(value,n)-chin)*scale+[CX,CY]
        if (p<0).any() or (p>=SIZE).any():
            raise ValueError('Trace outside the calibrated head plane')
        return np.rint(p).astype(int).tolist()
    c = front.get('contours')
    if not isinstance(c,dict):
        raise ValueError('Missing views.head_front.contours')
    out = dict(chin=chin.tolist(), scale=scale, rows={}, occlusions=[])
    for side in SIDES:
        data = c.get(side)
        if not isinstance(data,dict) or not isinstance(data.get('opening'),list) or len(data['opening'])<5:
            raise ValueError(f'{side}: trace the visible opening with at least five vertices')
        polygon = trace(data['opening'],len(data['opening']))
        lash = trace(data.get('lash'))
        if any((x-CX)*sign(side)<=0 for x,_ in polygon+lash):
            raise ValueError(f'{side}: points on wrong side of face')
        im = Image.new('1',(SIZE,SIZE))
        ImageDraw.Draw(im).polygon([tuple(p) for p in polygon], fill=1)
        out[side] = dict(mask=np.asarray(im,dtype=bool), lash=lash)
        measure_eye(out[side])
        if data.get('occluded'):
            out['occlusions'].append(side)
    for name in BANDS:
        (x0,y0),(x1,y1) = trace(c.get(name))
        if not x0<CX<x1 or abs(y0-y1)>2 or not CY-SPAN*.6<y0<CY:
            raise ValueError(f'{name}: expected a horizontal face-width segment above the chin')
        out[name] = [x0,x1]
        out['rows'][name] = round((y0+y1)/2)
    if out['rows']['jaw']<=out['rows']['lower_cheek']:
        raise ValueError('Jaw slice must be below the lower cheek slice')
    if c.get('occluded'):
        out['occlusions'].append('face')
    return out


def _depth(tris):
    """Opaque, +Z-facing ID projection; interpolate depth before separating lids from lashes."""
    depth = np.full(SIZE*SIZE,-np.inf)
    for start in range(0,len(tris),96):
        tri = tris[start:start+96]
        lo = np.clip(np.ceil(tri[:,:,:2].min(1)),0,SIZE).astype(int)
        hi = np.clip(np.floor(tri[:,:,:2].max(1))+1,0,SIZE).astype(int)
        widths = hi-lo
        counts = widths.prod(1)
        # Bound work for large off-scale triangles.
        if counts.sum()>2_000_000:
            for t in tri:
                np.maximum(depth,_depth(t[None]).ravel(),out=depth)
            continue
        ids = np.repeat(np.arange(len(tri)),counts)
        k = np.arange(len(ids)) - (counts.cumsum()-counts)[ids]
        x = lo[ids,0]+k%widths[ids,0]
        y = lo[ids,1]+k//widths[ids,0]
        a,b,c = tri[:,0], tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
        det = b[:,0]*c[:,1]-c[:,0]*b[:,1]
        dx,dy = x-a[ids,0], y-a[ids,1]
        ok = np.abs(det)>1e-9
        divisor = np.where(ok,det,1)[ids]
        u = (dx*c[ids,1]-dy*c[ids,0])/divisor
        v = (dy*b[ids,0]-dx*b[ids,1])/divisor
        inside = ok[ids] & (u>=-1e-7) & (v>=-1e-7) & (u+v<=1.0000001)
        z = a[ids,2]+u*b[ids,2]+v*c[ids,2]
        np.maximum.at(depth,(y*SIZE+x)[inside],z[inside])
    return depth.reshape(SIZE,SIZE)


def project_model(gltf, binary, head_m, chin_mm, target):
    """Use the actual neutral mesh at authored scale, not model-authored 2D traces."""
    if not np.isfinite([head_m,chin_mm]).all() or head_m<=0:
        raise ValueError('Invalid head height or chinY in anatomy.json')
    groups = {'face':[], 'eye':[], 'lash':[]}
    for node,idx,world in compute_scene_transforms(gltf)[2]:
        mesh = gltf['meshes'][idx]
        name = (mesh.get('name') or gltf['nodes'][node].get('name','')).lower()
        if name.startswith(('hair','headwear','bangs','fringe')):
            raise ValueError('Stage 3A requires the bare head before hair and headwear')
        role = {'face':'face','eye_l':'eye','eye_r':'eye','brows_lashes':'lash','lashes':'lash'}.get(name)
        if not role:
            continue
        for prim in mesh['primitives']:
            xyz = read_accessor(gltf,binary,prim['attributes']['POSITION'])
            p = xyz@world[:3,:3].T + world[:3,3]
            if not np.isfinite(p).all():
                raise ValueError('Non-finite face positions')
            p[:,0] = CX+p[:,0]*SPAN/head_m
            p[:,1] = CY-(p[:,1]-chin_mm*.001)*SPAN/head_m
            tri = extract_triangles(gltf,binary,prim,len(p))
            if tri.size and tri.min()>=0 and tri.max()<len(p):
                groups[role].append(p[tri])
    if not all(groups.values()):
        raise ValueError('Need Face, Eye_L/R and Brows_Lashes in the bare GLB')
    face,eye,ink = [_depth(np.concatenate(groups[k])) for k in ('face','eye','lash')]
    out = {'skin':np.isfinite(face),'ink':ink>np.maximum(face,eye)}
    for side in SIDES:
        half = (np.arange(SIZE)-CX)*sign(side)>0
        visible = largest_component((eye>np.maximum(face,ink)) & half)
        ys,xs = np.where(visible)
        if len(xs)<40:
            raise ValueError(f'{side}: no resolved eye opening')
        # Isolate a connected upper lash, rejecting the eyebrow and lower ticks.
        labels,n = label_components(out['ink'] & half,conn8=True)
        candidates = []
        for i in range(1,n+1):
            ly,lx = np.where(labels==i)
            if np.ptp(lx) < .5*np.ptp(xs) or np.median(ly)>ys.mean():
                continue
            contact = np.count_nonzero(visible[np.minimum(ly+1,SIZE-1),lx])
            if contact:
                candidates.append((contact,i))
        if not candidates:
            raise ValueError(f'{side}: upper lash cannot be separated; check the bare mesh')
        ly,lx = np.where(labels==max(candidates)[1])
        ends = sorted([lx.min(),lx.max()],reverse=side==SIDES[0])
        lash = [[int(x),float(np.median(ly[np.abs(lx-x)<=1]))] for x in ends]
        out[side] = dict(mask=visible,lash=lash)
    for name,row in target['rows'].items():
        if not (0 <= row < SIZE):
            raise ValueError('Face slice missing or clipped: '+name)
        xs = np.flatnonzero(out['skin'][row])
        if not len(xs) or xs[0]==0 or xs[-1]==SIZE-1:
            raise ValueError('Face slice missing or clipped: '+name)
        out[name] = [int(xs.min()),int(xs.max())]
    return out


def measure_eye(eye):
    y,x = np.where(eye['mask'])
    if len(x)<40 or np.ptp(x)<10 or np.ptp(y)<4:
        raise ValueError('Degenerate eye opening')
    side = SIDES[int(x.mean()>CX)]
    cols = [round(x.min()+p*np.ptp(x)) for p in (.1,.9)]
    if side==SIDES[0]:
        cols.reverse()
    def chord(f):
        points = []
        for col in cols:
            hits = y[x==col]
            if not len(hits):
                raise ValueError('Disconnected opening at a lid sampling column')
            points.append([col,f(float(hits.min()),float(hits.max()))])
        return line_angle(points,side)
    return dict(center=[float((x.min()+x.max())/2),float((y.min()+y.max())/2)],
                width=int(np.ptp(x)+1),height=int(np.ptp(y)+1),
                upper_deg=chord(min),lower_deg=chord(max),axis_deg=chord(lambda a,b:(a+b)/2),
                lash_deg=line_angle(eye['lash'],side))


def _iou(a,b):
    return float((a & b).sum()/(a | b).sum())


def compare(target,model):
    issues,eyes,widths = [],{},{}
    for side in SIDES:
        ref,cur = target[side],model[side]
        a,b = measure_eye(ref),measure_eye(cur)
        shift = np.subtract(a['center'],b['center'])
        dx,dy = np.rint(shift).astype(int)
        aligned = np.zeros_like(cur['mask'])
        y,x = np.where(cur['mask'])
        x,y = x+dx,y+dy
        valid = (x>=0)&(x<SIZE)&(y>=0)&(y<SIZE)
        aligned[y[valid],x[valid]]=True
        values = {k:b[k]-a[k] for k in ('upper_deg','lower_deg','axis_deg','lash_deg')}
        values.update(lash_tip_px=float(np.linalg.norm(np.subtract(cur['lash'][1],ref['lash'][1]))),
                      width_ratio=b['width']/a['width']-1,height_ratio=b['height']/a['height']-1,
                      center_px=float(np.linalg.norm(shift)),locked_iou=_iou(ref['mask'],cur['mask']),
                      centered_iou=_iou(ref['mask'],aligned))
        for key,val in values.items():
            threshold=LIMITS[key]
            if (val<threshold if key.endswith('_iou') else abs(val)>threshold):
                issues.append(f'[{side}] {key} {val:+.4f} (limit {threshold:g})')
        eyes[side] = dict(target=a,model=b,correct_out_px=float(shift[0]*sign(side)),
                          correct_down_px=float(shift[1]),**values)
    for name in BANDS:
        a,b = target[name],model[name]
        widths[name] = (b[1]-b[0])/(a[1]-a[0])-1
        if abs(widths[name])>LIMITS['band_ratio']:
            issues.append(f'[{name}] width {widths[name]:+.2%} (limit {LIMITS["band_ratio"]:.0%})')
    blocked = target.get('occlusions',[])
    return dict(status='REVIEW' if blocked else 'FAIL' if issues else 'PASS',eyes=eyes,width_delta=widths,
                failures=issues,warnings=['Occluded: '+k for k in blocked],limits=LIMITS)
