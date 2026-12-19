"""Stage 3A acceptance cases. Coordinates below are synthetic, not character presets."""
import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qa_lib.cv.face_priors import measure_eye, compare, line_angle, make_target, project_model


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


if __name__ == '__main__':
    unittest.main()
