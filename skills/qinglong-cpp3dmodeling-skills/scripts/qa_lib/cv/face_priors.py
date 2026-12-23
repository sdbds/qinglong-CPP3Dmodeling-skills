"""Pre-hair contour priors on one chin-locked, front orthographic plane."""
import math
import numpy as np
from PIL import Image, ImageDraw
from ..gltf_io import (
    build_skin_joint_mats,
    compute_lbs_matrices,
    compute_scene_transforms,
    extract_triangles,
    is_int,
    read_accessor,
)
from ..mesh_roles import (
    _NON_SKIN_MAT_EXCLUDE,
    _STRICT_HEADWEAR_TOKENS,
    is_eyeball_name,
    is_facial_skin_mesh_name,
    is_hair_base_vol_name,
    is_hair_dynamic_mesh_name,
    is_lash_mesh_name,
    is_outline_material,
    tokenize_set,
)
from .image_ops import label_components, largest_component
from .ortho import ortho_depth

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
        if isinstance(data,dict) and data.get('occluded') is True:
            # A visible fragment is not a smaller eye. Never fit a lid to the edge of a bang.
            out['occlusions'].append(side)
            out[side] = None
            continue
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
        if data.get('occluded', False) is not False:
            raise ValueError(f'{side}: occluded must be a boolean')
    if 'occluded' in c and not isinstance(c['occluded'], bool):
        raise ValueError('contours: occluded must be a boolean')
    face_occluded = c.get('occluded') is True
    for name in BANDS:
        if face_occluded and c.get(name) is None:
            out[name] = None
            continue
        (x0,y0),(x1,y1) = trace(c.get(name))
        if not x0<CX<x1 or abs(y0-y1)>2 or not CY-SPAN*.6<y0<CY:
            raise ValueError(f'{name}: expected a horizontal face-width segment above the chin')
        out[name] = [x0,x1]
        out['rows'][name] = round((y0+y1)/2)
    if 'jaw' in out['rows'] and 'lower_cheek' in out['rows'] and out['rows']['jaw']<=out['rows']['lower_cheek']:
        raise ValueError('Jaw slice must be below the lower cheek slice')
    if face_occluded:
        out['occlusions'].append('face')
    return out


def _depth(tris):
    """Opaque, +Z-facing ID projection; interpolate depth before separating lids from lashes."""
    if len(tris) == 0:
        return np.full((SIZE, SIZE), -np.inf)
    b, c = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    det = c[:, 0] * b[:, 1] - b[:, 0] * c[:, 1]
    return ortho_depth(tris[det > 1e-9], (SIZE, SIZE))


def _mesh_role(raw_name):
    low = (raw_name or '').lower()
    explicit = {
        'face': 'face', 'head': 'face', 'body_head': 'face',
        'eye_l': 'eye', 'eye_r': 'eye', 'eyeball_l': 'eye', 'eyeball_r': 'eye', 'eyes': 'eye', 'eyeballs': 'eye',
        'brows_lashes': 'lash', 'lashes': 'lash', 'lashes_l': 'lash', 'lashes_r': 'lash',
    }.get(low)
    if explicit:
        return explicit
    if is_lash_mesh_name(raw_name):
        return 'lash'
    if is_eyeball_name(raw_name):
        return 'eye'
    if is_facial_skin_mesh_name(raw_name):
        return 'face'
    return None


def project_model(gltf, binary, head_m, chin_mm, target):
    """Use the actual neutral mesh at authored scale, not model-authored 2D traces."""
    if not np.isfinite([head_m,chin_mm]).all() or head_m<=0:
        raise ValueError('Invalid head height or chinY in anatomy.json')
    occlusions = set(target.get('occlusions', ()))
    nodes = gltf.get('nodes') if isinstance(gltf.get('nodes'), list) else []
    meshes = gltf.get('meshes') if isinstance(gltf.get('meshes'), list) else []
    materials = gltf.get('materials') if isinstance(gltf.get('materials'), list) else []
    _, world_mats, instances = compute_scene_transforms(gltf, include_skin=True)
    acc_cache, skin_cache = {}, {}
    eye4 = np.eye(4, dtype=np.float64)
    groups = {'face':[], 'eye':[], 'lash':[]}
    for node,idx,world,skin_idx in instances:
        mesh = meshes[idx]
        node_name = nodes[node].get('name', '') if is_int(node) and 0 <= node < len(nodes) and isinstance(nodes[node], dict) else ''
        raw_name = mesh.get('name') or node_name
        name = raw_name.lower()
        toks = tokenize_set(raw_name)
        if (
            name.startswith(('hair','headwear','bangs','fringe'))
            or is_hair_base_vol_name(raw_name)
            or is_hair_dynamic_mesh_name(raw_name)
            or bool(toks & _STRICT_HEADWEAR_TOKENS)
        ):
            raise ValueError('Stage 3A requires the bare head before hair and headwear')
        base_role = _mesh_role(raw_name)
        joint_mats = None
        use_lbs = False
        if skin_idx is not None:
            if skin_idx not in skin_cache:
                jm = build_skin_joint_mats(gltf, binary, skin_idx, world_mats, acc_cache=acc_cache)
                is_id = bool(jm is not None and np.allclose(jm, eye4[None, :, :], atol=1e-6))
                skin_cache[skin_idx] = (jm, is_id)
            joint_mats, is_id = skin_cache[skin_idx]
            use_lbs = (joint_mats is not None) and (not is_id)
        use_world = (skin_idx is None) or (joint_mats is None)
        flip_winding = use_world and (float(np.linalg.det(world[:3, :3])) < 0.0)
        for prim in mesh.get('primitives') or ():
            if not isinstance(prim, dict):
                continue
            mat_i = prim.get('material')
            mat = materials[mat_i] if is_int(mat_i) and 0 <= mat_i < len(materials) and isinstance(materials[mat_i], dict) else {}
            if is_outline_material(mat):
                continue
            mat_name = str(mat.get('name') or '')
            role = base_role
            if mat_name:
                if is_lash_mesh_name(mat_name):
                    role = 'lash'
                elif is_eyeball_name(mat_name):
                    role = 'eye'
                elif role == 'face' and (tokenize_set(mat_name) & _NON_SKIN_MAT_EXCLUDE):
                    continue
                elif role is None and is_facial_skin_mesh_name(mat_name):
                    role = 'face'
            if not role:
                continue
            attrs = prim.get('attributes') if isinstance(prim.get('attributes'), dict) else {}
            if 'POSITION' not in attrs:
                continue
            xyz = read_accessor(gltf, binary, attrs['POSITION'], acc_cache=acc_cache).astype(np.float64)
            if xyz.ndim != 2 or xyz.shape[1] < 3:
                raise ValueError('Non-VEC3 face positions')
            M_v = None
            if not use_world:
                if use_lbs:
                    j0 = read_accessor(gltf, binary, attrs['JOINTS_0'], acc_cache=acc_cache) if 'JOINTS_0' in attrs else None
                    w0 = read_accessor(gltf, binary, attrs['WEIGHTS_0'], acc_cache=acc_cache) if 'WEIGHTS_0' in attrs else None
                    j1 = read_accessor(gltf, binary, attrs['JOINTS_1'], acc_cache=acc_cache) if 'JOINTS_1' in attrs else None
                    w1 = read_accessor(gltf, binary, attrs['WEIGHTS_1'], acc_cache=acc_cache) if 'WEIGHTS_1' in attrs else None
                    M_v = compute_lbs_matrices(joint_mats, j0, w0, j1, w1, len(xyz), eye4)
                if M_v is not None:
                    p = np.einsum('vij,vj->vi', M_v[:, :3, :3], xyz[:, :3]) + M_v[:, :3, 3]
                else:
                    p = xyz[:, :3].copy()
            else:
                p = xyz[:, :3]@world[:3,:3].T + world[:3,3]
            if not np.isfinite(p).all():
                raise ValueError('Non-finite face positions')
            p[:,0] = CX+p[:,0]*SPAN/head_m
            p[:,1] = CY-(p[:,1]-chin_mm*.001)*SPAN/head_m
            tri = extract_triangles(gltf,binary,prim,len(p),acc_cache=acc_cache)
            if tri.size and tri.min()>=0 and tri.max()<len(p):
                if M_v is not None:
                    neg = np.linalg.det(M_v[tri[:, 0], :3, :3]) < 0.0
                    if np.any(neg):
                        tri = tri.copy()
                        tri[neg] = tri[neg][:, [0, 2, 1]]
                elif flip_winding:
                    tri = tri[:, [0, 2, 1]]
                groups[role].append(p[tri])
    need_eyes = any(s not in occlusions for s in SIDES)
    if not groups['face'] or (need_eyes and (not groups['eye'] or not groups['lash'])):
        raise ValueError('Need Face, Eye_L/R and Brows_Lashes in the bare GLB')
    face,eye,ink = [
        _depth(np.concatenate(groups[k])) if groups[k] else np.full((SIZE, SIZE), -np.inf)
        for k in ('face','eye','lash')
    ]
    out = {'skin':np.isfinite(face),'ink':ink>np.maximum(face,eye)}
    for side in SIDES:
        if side in occlusions:
            out[side] = None
            continue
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
    rows = target.get('rows', {})
    for name in BANDS:
        if name not in rows:
            out[name] = None
    for name, row in rows.items():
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
    blocked = target.get('occlusions',[])
    for side in SIDES:
        if side in blocked:
            eyes[side] = {'status': 'OCCLUDED'}
            continue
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
        a, b = target.get(name), model.get(name)
        if a is not None and b is not None:
            widths[name] = (b[1]-b[0])/(a[1]-a[0])-1
            if abs(widths[name])>LIMITS['band_ratio']:
                issues.append(f'[{name}] width {widths[name]:+.2%} (limit {LIMITS["band_ratio"]:.0%})')
    return dict(status='FAIL' if issues else 'REVIEW' if blocked else 'PASS',eyes=eyes,width_delta=widths,
                failures=issues,warnings=['Occluded: '+k for k in blocked],limits=LIMITS)
