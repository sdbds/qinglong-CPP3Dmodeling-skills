"""Stage 3A acceptance cases. Coordinates below are synthetic, not character presets."""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from qa_lib.cv.face_priors import SIZE, measure_eye, compare, line_angle, make_target, project_model


def _make_bare_head_gltf():
    """Minimal synthetic bare-head glTF (Face, Eye_L, Eye_R, Brows_Lashes) for projection tests."""
    buf = bytearray()
    views, accessors, meshes, nodes = [], [], [], []

    def add_quad_mesh(name, quads):
        verts = []
        for x0, x1, y0, y1, z in quads:
            verts.extend([
                [x0, y0, z], [x1, y0, z], [x1, y1, z],
                [x0, y0, z], [x1, y1, z], [x0, y1, z],
            ])
        arr = np.asarray(verts, dtype='<f4')
        views.append({'buffer': 0, 'byteOffset': len(buf), 'byteLength': arr.nbytes})
        buf.extend(arr.tobytes())
        accessors.append({'bufferView': len(views) - 1, 'componentType': 5126, 'count': len(arr), 'type': 'VEC3'})
        meshes.append({'name': name, 'primitives': [{'attributes': {'POSITION': len(accessors) - 1}}]})
        nodes.append({'name': name, 'mesh': len(meshes) - 1})

    add_quad_mesh('Face', [(-0.07, 0.07, 1.430, 1.650, 0.0)])
    add_quad_mesh('Eye_L', [(0.015, 0.045, 1.520, 1.540, 0.01)])
    add_quad_mesh('Eye_R', [(-0.045, -0.015, 1.520, 1.540, 0.01)])
    add_quad_mesh('Brows_Lashes', [
        (0.015, 0.045, 1.539, 1.545, 0.02),
        (-0.045, -0.015, 1.539, 1.545, 0.02),
    ])
    gltf = {
        'asset': {'version': '2.0'},
        'scene': 0,
        'scenes': [{'nodes': list(range(len(nodes)))}],
        'nodes': nodes,
        'meshes': meshes,
        'buffers': [{'byteLength': len(buf)}],
        'bufferViews': views,
        'accessors': accessors,
    }
    return gltf, bytes(buf)


def _write_glb(path, gltf, binary):
    js = json.dumps(gltf).encode('utf-8')
    js += b' ' * ((-len(js)) % 4)
    bd = binary + b'\x00' * ((-len(binary)) % 4)
    total = 12 + 8 + len(js) + 8 + len(bd)
    path.write_bytes(
        struct.pack('<4sII', b'glTF', 2, total)
        + struct.pack('<I4s', len(js), b'JSON') + js
        + struct.pack('<I4s', len(bd), b'BIN\x00') + bd
    )


class Priors(unittest.TestCase):
    def setUp(self):
        self.front = {
            'chin_xy': [.5, .84], 'crown_xy': [.5, .2],
            'contours': {
                'jaw': [[.42, .8], [.58, .8]],
                'lower_cheek': [[.36, .75], [.64, .75]],
                'viewer_right': {'opening': [[.54,.52],[.59,.47],[.66,.51],[.61,.56],[.56,.55]],
                                 'lash': [[.54,.52],[.69,.55]]},
            }}
        self.front['contours']['viewer_left'] = {
            field: [[1-x,y] for x,y in points]
            for field,points in self.front['contours']['viewer_right'].items()
        }
        self.target = make_target(self.front, (1000,1000))

    def test_sign_is_towards_temple_on_both_sides(self):
        for side, sign in [('viewer_left', -1), ('viewer_right', 1)]:
            self.assertAlmostEqual(line_angle([[0,0],[100*sign,32]],side),17.7447,places=3)
            self.assertLess(line_angle([[0,0],[100*sign,-6]],side),0)
        left,right=[measure_eye(self.target[s]) for s in ('viewer_left','viewer_right')]
        for key in ('upper_deg','lower_deg','axis_deg','lash_deg'):
            self.assertAlmostEqual(left[key],right[key],places=1)

    def test_translation_diagnostic_does_not_hide_drift(self):
        self.assertEqual(compare(self.target,self.target)['status'],'PASS')
        moved=dict(self.target)
        eye=self.target['viewer_right']
        moved['viewer_right']=dict(eye,mask=np.roll(eye['mask'],32,axis=1))
        result=compare(self.target,moved)
        self.assertEqual(result['status'],'FAIL')
        outcome=result['eyes']['viewer_right']
        self.assertAlmostEqual(outcome['centered_iou'],1)
        self.assertLess(outcome['locked_iou'],.8)
        self.assertLess(outcome['correct_out_px'],0)

    def test_reversed_wing_and_broad_jaw(self):
        model=dict(self.target)
        eye=self.target['viewer_left']
        model['viewer_left']=dict(eye,lash=[[470,520],[320,510]])
        model['jaw']=[400,624]
        result=compare(self.target,model)
        self.assertEqual(result['status'],'FAIL')
        self.assertTrue(any('lash_deg' in reason for reason in result['failures']))
        self.assertTrue(any('jaw' in reason for reason in result['failures']))

    def test_incomplete_or_occluded_cannot_pass(self):
        del self.front['contours']['viewer_left']['lash']
        with self.assertRaises(ValueError):
            make_target(self.front, (1000,1000))
        obscured=dict(self.target,occlusions=['viewer_left'])
        self.assertEqual(compare(obscured, self.target)['status'],'REVIEW')

    def test_occluded_fragment_never_produces_eye_corrections(self):
        self.front['contours']['viewer_left'] = {'occluded':True}
        target = make_target(self.front, (1000,1000))
        result = compare(target, self.target)
        self.assertEqual(result['status'], 'REVIEW')
        self.assertEqual(result['eyes']['viewer_left'], {'status':'OCCLUDED'})
        self.assertEqual(result['eyes']['viewer_right']['locked_iou'], 1.)
        self.assertFalse(result['failures'])
        self.front['contours']['viewer_left'] = {'occluded':'true'}
        with self.assertRaises(ValueError):
            make_target(self.front, (1000,1000))

    def test_no_early_pass_on_missing_geometry(self):
        with self.assertRaises(ValueError):
            project_model({'nodes': [],'meshes': []},b'',.22,1430,self.target)

    def test_project_model_rejects_out_of_bounds_row_indices(self):
        gltf, binary = _make_bare_head_gltf()
        ok = project_model(gltf, binary, 0.22, 1430.0, {'rows': {'jaw': 775, 'lower_cheek': 690}})
        self.assertIn('jaw', ok)
        for bad_row in (-1, -10, SIZE, SIZE + 10):
            with self.subTest(bad_row=bad_row), self.assertRaises(ValueError):
                project_model(gltf, binary, 0.22, 1430.0, {'rows': {'jaw': bad_row, 'lower_cheek': 690}})

    def test_occluded_eye_never_masks_visible_eye_or_jaw_failure(self):
        self.front['contours']['viewer_left'] = {'occluded': True}
        target = make_target(self.front, (1000, 1000))
        self.assertEqual(compare(target, self.target)['status'], 'REVIEW')

        bad_jaw = dict(self.target, jaw=[400, 624])
        res_jaw = compare(target, bad_jaw)
        self.assertEqual(res_jaw['status'], 'FAIL')
        self.assertTrue(any('[jaw]' in r for r in res_jaw['failures']))
        self.assertIn('Occluded: viewer_left', res_jaw['warnings'])

        bad_eye = dict(self.target)
        eye_r = self.target['viewer_right']
        bad_eye['viewer_right'] = dict(eye_r, mask=np.roll(eye_r['mask'], 32, axis=1))
        res_eye = compare(target, bad_eye)
        self.assertEqual(res_eye['status'], 'FAIL')
        self.assertTrue(any('[viewer_right]' in r for r in res_eye['failures']))

        self.front['contours']['occluded'] = 'yes'
        with self.assertRaises(ValueError):
            make_target(self.front, (1000, 1000))
        self.front['contours']['occluded'] = True
        self.front['contours']['jaw'] = None
        face_occ_target = make_target(self.front, (1000, 1000))
        self.assertIn('face', face_occ_target['occlusions'])
        self.assertEqual(compare(face_occ_target, bad_jaw)['status'], 'REVIEW')

    def test_project_model_backface_culling_roles_and_occlusion_skip(self):
        # Build bare head using role variants (Head, Eyeball_R, Lashes_R) with viewer_left occluded
        # and a -Z back-facing triangle placed at z=+0.05 in front of viewer_right eye (must be culled!).
        buf = bytearray()
        views, accessors, meshes, nodes = [], [], [], []

        def add_tris(name, tris_list):
            arr = np.asarray(tris_list, dtype='<f4').reshape(-1, 3)
            views.append({'buffer': 0, 'byteOffset': len(buf), 'byteLength': arr.nbytes})
            buf.extend(arr.tobytes())
            accessors.append({'bufferView': len(views) - 1, 'componentType': 5126, 'count': len(arr), 'type': 'VEC3'})
            meshes.append({'name': name, 'primitives': [{'attributes': {'POSITION': len(accessors) - 1}}]})
            nodes.append({'name': name, 'mesh': len(meshes) - 1})

        def quad_ccw(x0, x1, y0, y1, z):
            return [
                [[x0, y0, z], [x1, y0, z], [x1, y1, z]],
                [[x0, y0, z], [x1, y1, z], [x0, y1, z]],
            ]

        def quad_cw_backface(x0, x1, y0, y1, z):
            return [
                [[x0, y0, z], [x1, y1, z], [x1, y0, z]],
                [[x0, y0, z], [x0, y1, z], [x1, y1, z]],
            ]

        add_tris('Head', quad_ccw(-0.07, 0.07, 1.430, 1.650, 0.0) + quad_cw_backface(0.010, 0.050, 1.515, 1.548, 0.05))
        add_tris('Eyeball_L', quad_ccw(0.015, 0.045, 1.520, 1.540, 0.01))
        add_tris('Lashes_L', quad_ccw(0.015, 0.045, 1.539, 1.545, 0.02))
        gltf = {
            'asset': {'version': '2.0'},
            'scene': 0,
            'scenes': [{'nodes': list(range(len(nodes)))}],
            'nodes': nodes,
            'meshes': meshes,
            'buffers': [{'byteLength': len(buf)}],
            'bufferViews': views,
            'accessors': accessors,
        }
        proj = project_model(
            gltf, bytes(buf), 0.22, 1430.0,
            {'rows': {'jaw': 775, 'lower_cheek': 690}, 'occlusions': ['viewer_left']},
        )
        self.assertIsNone(proj['viewer_left'])
        self.assertIsNotNone(proj['viewer_right'])
        self.assertGreater(int(proj['viewer_right']['mask'].sum()), 40)

    def test_tuning_head_params_mm_works_without_reprepare_until_head_height_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / 'head_front.png'
            Image.new('RGB', (1000, 1000), 'white').save(ref)
            anchors = root / 'face_anchors.json'
            anchors.write_text(json.dumps({'views': {'head_front': self.front}}), encoding='utf-8')
            anatomy = root / 'anatomy.json'
            anatomy.write_text(json.dumps({
                'head_height_crown_to_chin_m': 0.22,
                'head_params_mm': {'chinY': 1430.0, 'jawWidth': 108.0},
            }), encoding='utf-8')
            model = root / 'bare_head.glb'
            _write_glb(model, *_make_bare_head_gltf())
            out_dir = root / 'out'

            prep = subprocess.run(
                [sys.executable, '-B', ROOT / 'scripts/check_face_priors.py', '--prepare',
                 '--reference', ref, '--anchors', anchors, '--anatomy', anatomy, '--out-dir', out_dir],
                cwd=root, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)

            # Edit head_params_mm sliders without re-running --prepare -> must evaluate without ERROR
            anatomy.write_text(json.dumps({
                'head_height_crown_to_chin_m': 0.22,
                'head_params_mm': {'chinY': 1431.0, 'jawWidth': 112.0, 'cheekFullness': 4.5},
            }), encoding='utf-8')
            tuned = subprocess.run(
                [sys.executable, '-B', ROOT / 'scripts/check_face_priors.py', '--model', model,
                 '--reference', ref, '--anchors', anchors, '--anatomy', anatomy, '--out-dir', out_dir],
                cwd=root, capture_output=True, text=True, timeout=60,
            )
            self.assertIn(tuned.returncode, (0, 1), tuned.stdout + tuned.stderr)
            tuned_rep = json.loads((out_dir / 'face_priors_report.json').read_text(encoding='utf-8'))
            self.assertEqual(tuned_rep['phase'], 'bare_head')
            self.assertNotEqual(tuned_rep['status'], 'ERROR')

            # Changing head_height_crown_to_chin_m must trigger calibration mismatch ERROR (exit 2)
            anatomy.write_text(json.dumps({
                'head_height_crown_to_chin_m': 0.24,
                'head_params_mm': {'chinY': 1431.0, 'jawWidth': 112.0},
            }), encoding='utf-8')
            stale = subprocess.run(
                [sys.executable, '-B', ROOT / 'scripts/check_face_priors.py', '--model', model,
                 '--reference', ref, '--anchors', anchors, '--anatomy', anatomy, '--out-dir', out_dir],
                cwd=root, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(stale.returncode, 2, stale.stdout + stale.stderr)
            stale_rep = json.loads((out_dir / 'face_priors_report.json').read_text(encoding='utf-8'))
            self.assertEqual(stale_rep['status'], 'ERROR')
            self.assertTrue(any('Source or calibration changed' in f for f in stale_rep['failures']), stale_rep)

    def test_cli_accepts_head_front_and_front_anchor_keys(self):
        for view_key in ('head_front', 'front'):
            with self.subTest(view_key=view_key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ref = root / 'head_front.png'
                Image.new('RGB', (1000, 1000), 'white').save(ref)
                anchors = root / 'face_anchors.json'
                anchors.write_text(json.dumps({'views': {view_key: self.front}}), encoding='utf-8')
                anatomy = root / 'anatomy.json'
                anatomy.write_text(json.dumps({
                    'head_height_crown_to_chin_m': 0.22,
                    'head_params_mm': {'chinY': 1430.0},
                }), encoding='utf-8')
                out_dir = root / 'out'
                run = subprocess.run(
                    [sys.executable, '-B', ROOT / 'scripts/check_face_priors.py', '--prepare',
                     '--reference', ref, '--anchors', anchors, '--anatomy', anatomy, '--out-dir', out_dir],
                    cwd=root, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                report = json.loads((out_dir / 'face_priors_report.json').read_text(encoding='utf-8'))
                self.assertEqual(report['status'], 'REVIEW')

    def test_partial_face_band_occlusion_validates_lower_cheek(self):
        self.front['contours']['occluded'] = True
        self.front['contours']['jaw'] = None
        partial_target = make_target(self.front, (1000, 1000))
        self.assertIn('face', partial_target['occlusions'])
        self.assertIsNone(partial_target['jaw'])
        self.assertIsNotNone(partial_target['lower_cheek'])
        self.assertEqual(set(partial_target['rows'].keys()), {'lower_cheek'})

        # Matching lower_cheek (even if jaw differs) -> REVIEW without failures
        res_ok = compare(partial_target, dict(self.target, jaw=[400, 624]))
        self.assertEqual(res_ok['status'], 'REVIEW')
        self.assertFalse(res_ok['failures'])
        self.assertIn('lower_cheek', res_ok['width_delta'])
        self.assertNotIn('jaw', res_ok['width_delta'])

        # Out-of-spec lower_cheek -> FAIL even when 'face' is in occlusions
        res_wide = compare(partial_target, dict(self.target, lower_cheek=[330, 694]))
        self.assertEqual(res_wide['status'], 'FAIL')
        self.assertTrue(any('[lower_cheek]' in f for f in res_wide['failures']), res_wide['failures'])

        # End-to-end project_model with partial band occlusion projects lower_cheek while keeping jaw=None
        gltf_wide, bin_wide = _make_bare_head_gltf()
        proj_wide = project_model(gltf_wide, bin_wide, 0.22, 1430.0, partial_target)
        self.assertIsNone(proj_wide['jaw'])
        self.assertIsNotNone(proj_wide['lower_cheek'])
        res_proj_wide = compare(
            partial_target,
            dict(self.target, jaw=proj_wide['jaw'], lower_cheek=proj_wide['lower_cheek']),
        )
        self.assertEqual(res_proj_wide['status'], 'FAIL')
        self.assertTrue(any('[lower_cheek]' in f for f in res_proj_wide['failures']), res_proj_wide['failures'])

        # Narrow bare-head Face quad to match target lower_cheek width (~280 px -> hw = 0.048125 m)
        gltf_fit, bin_fit = _make_bare_head_gltf()
        hw = 0.048125
        fit_face = np.asarray([
            [-hw, 1.430, 0.0], [hw, 1.430, 0.0], [hw, 1.650, 0.0],
            [-hw, 1.430, 0.0], [hw, 1.650, 0.0], [-hw, 1.650, 0.0],
        ], dtype='<f4').tobytes()
        bin_fit_patched = fit_face + bin_fit[len(fit_face):]
        proj_fit = project_model(gltf_fit, bin_fit_patched, 0.22, 1430.0, partial_target)
        self.assertIsNone(proj_fit['jaw'])
        self.assertIsNotNone(proj_fit['lower_cheek'])
        res_proj_fit = compare(
            partial_target,
            dict(self.target, jaw=proj_fit['jaw'], lower_cheek=proj_fit['lower_cheek']),
        )
        self.assertEqual(res_proj_fit['status'], 'REVIEW')
        self.assertFalse(res_proj_fit['failures'])
        self.assertLess(abs(res_proj_fit['width_delta']['lower_cheek']), 0.02)

    def test_skinned_negative_det_winding_invalid_skin_world_and_plate_occluded_label(self):
        from check_face_priors import REF, plate

        # 1) Skinned mesh with negative-determinant LBS bone (scale [-1, 1, 1]) must flip triangle winding
        buf = bytearray()
        views, accessors = [], []

        def add_acc(arr, acc_type, comp_type=5126):
            raw = arr.tobytes()
            pad = (-len(buf)) % 4
            if pad:
                buf.extend(b'\x00' * pad)
            views.append({'buffer': 0, 'byteOffset': len(buf), 'byteLength': len(raw)})
            buf.extend(raw)
            accessors.append({'bufferView': len(views) - 1, 'componentType': comp_type, 'count': len(arr), 'type': acc_type})
            return len(accessors) - 1

        # Locally +Z front-facing (CCW) quad: under bone scale [-1, 1, 1], X flips so it would be culled unless winding flips
        face_pos = np.asarray([
            [-0.07, 1.430, 0.0], [0.07, 1.430, 0.0], [0.07, 1.650, 0.0],
            [-0.07, 1.430, 0.0], [0.07, 1.650, 0.0], [-0.07, 1.650, 0.0],
        ], dtype='<f4')
        p_acc = add_acc(face_pos, 'VEC3', 5126)
        j_acc = add_acc(np.zeros((6, 4), dtype='<u2'), 'VEC4', 5123)
        w_arr = np.zeros((6, 4), dtype='<f4')
        w_arr[:, 0] = 1.0
        w_acc = add_acc(w_arr, 'VEC4', 5126)
        ibm_acc = add_acc(np.eye(4, dtype='<f4')[None, :, :], 'MAT4', 5126)

        gltf_skin = {
            'asset': {'version': '2.0'},
            'scene': 0,
            'scenes': [{'nodes': [0, 1]}],
            'nodes': [
                {'name': 'HeadBone', 'scale': [-1.0, 1.0, 1.0]},
                {'name': 'Face', 'mesh': 0, 'skin': 0},
            ],
            'skins': [{'joints': [0], 'inverseBindMatrices': ibm_acc}],
            'meshes': [{'name': 'Face', 'primitives': [{'attributes': {'POSITION': p_acc, 'JOINTS_0': j_acc, 'WEIGHTS_0': w_acc}}]}],
            'buffers': [{'byteLength': len(buf)}],
            'bufferViews': views,
            'accessors': accessors,
        }
        proj_skin = project_model(
            gltf_skin, bytes(buf), 0.22, 1430.0,
            {'rows': {'lower_cheek': 750}, 'occlusions': ['viewer_left', 'viewer_right', 'face']},
        )
        self.assertIsNotNone(proj_skin['lower_cheek'])

        # 2) Invalid skin_idx must fall back to node world transform instead of raw local coordinates
        local_face = np.asarray([
            [-0.07, 0.0, 0.0], [0.07, 0.0, 0.0], [0.07, 0.22, 0.0],
            [-0.07, 0.0, 0.0], [0.07, 0.22, 0.0], [-0.07, 0.22, 0.0],
        ], dtype='<f4')
        gltf_inv = {
            'asset': {'version': '2.0'},
            'scene': 0,
            'scenes': [{'nodes': [0]}],
            'nodes': [{'name': 'Face', 'mesh': 0, 'skin': 99, 'translation': [0.0, 1.430, 0.0]}],
            'skins': [],
            'meshes': [{'name': 'Face', 'primitives': [{'attributes': {'POSITION': 0}}]}],
            'buffers': [{'byteLength': local_face.nbytes}],
            'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': local_face.nbytes}],
            'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 6, 'type': 'VEC3'}],
        }
        proj_inv = project_model(
            gltf_inv, local_face.tobytes(), 0.22, 1430.0,
            {'rows': {'lower_cheek': 750}, 'occlusions': ['viewer_left', 'viewer_right', 'face']},
        )
        self.assertIsNotNone(proj_inv['lower_cheek'])

        # 3) plate() draws '<SIDE>: OCCLUDED' inside crop((0, 90, SIZE, 898)) without double-drawing on overlay
        self.front['contours']['viewer_left'] = {'occluded': True}
        occ_target = make_target(self.front, (1000, 1000))
        occ_model = dict(self.target, viewer_left=None, skin=np.zeros((SIZE, SIZE), dtype=bool), ink=np.zeros((SIZE, SIZE), dtype=bool))
        rep = compare(occ_target, occ_model)
        photo = Image.new('RGB', (1000, 1000), 'white')
        comp = np.asarray(plate(photo, occ_target, occ_model, rep))
        ref_rgb = np.array([int(REF[1:3], 16), int(REF[3:5], 16), int(REF[5:7], 16)], dtype=np.int32)
        for panel_i in range(3):
            top_band = comp[54:95, panel_i * 640:panel_i * 640 + 300].astype(np.int32)
            hits = int(np.sum(np.linalg.norm(top_band - ref_rgb[None, None, :], axis=2) < 40.0))
            self.assertGreater(hits, 20, f'Missing OCCLUDED label in panel {panel_i}')
        np.testing.assert_array_equal(comp[54:90, 0:260], comp[54:90, 1280:1540])


if __name__ == '__main__':
    unittest.main()
