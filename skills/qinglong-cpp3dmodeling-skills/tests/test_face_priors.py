"""Stage 3A acceptance cases. Coordinates below are synthetic, not character presets."""
import json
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


if __name__ == '__main__':
    unittest.main()
