import unittest
from unittest.mock import patch

import numpy as np

from predict_clip_classifier import main, prediction_result


class PredictionTests(unittest.TestCase):
    def test_threshold_is_inclusive_and_applied_per_class(self):
        result = prediction_result(np.asarray([0.49, 0.5, 0.51] + [0.] * 7), 0.5)
        self.assertEqual(list(result['predictions'].values())[:3], [False, True, True])
        self.assertEqual(len(result['probabilities']), 10)

    def test_invalid_threshold_rejected_before_loading_model(self):
        for value in ['-0.1', '1.1', 'nan', 'inf']:
            with self.subTest(value=value), patch('sys.argv', ['predict_clip_classifier.py',
                    '--run-dir', 'unused', '--audio', 'unused.wav', '--threshold', value]), \
                    patch('sys.stderr'), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)
