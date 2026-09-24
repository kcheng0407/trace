"""Check the documented dataset entry points without loading clinical records."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from ours import utils
from data import data_utils

ROOT = Path(__file__).resolve().parents[1]


class ReleasePathsTests(unittest.TestCase):
    def test_training_dataset_presets_from_arbitrary_cwd(self):
        expected = {
            'P12': (4, 1, 7, 150, '1.41e-05', '5'),
            'P19': (8, 3, 9, 150, '3.16e-04', '20'),
            'MIMICIII': (8, 1, 7, 100, '2.00e-04', '20'),
        }
        env = {k: v for k, v in os.environ.items() if not k.startswith('TRACE_')}
        for dataset, (heads, layers, window, epochs, lr, cls) in expected.items():
            with self.subTest(dataset=dataset):
                output = subprocess.check_output(
                    ['bash', str(ROOT / 'ours/scripts/train.sh'), '103'], cwd='/tmp',
                    env={**env, 'DATA': dataset, 'DRY_RUN': '1'}, text=True)
                settings, command = output.splitlines()
                self.assertIn(f'TRACE_HEADS={heads}', settings)
                self.assertIn(f'TRACE_LAYERS={layers}', settings)
                words = shlex.split(command)[2:]
                args = dict(zip(words[::2], words[1::2]))
                for key, value in {'--window_size': str(window), '--epochs': str(epochs),
                                   '--lr_cls': lr, '--lambda_cls': cls,
                                   '--seed': '103', '--data': dataset}.items():
                    self.assertEqual(args[key], value)

    def test_generated_cache_is_loaded_without_a_manual_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'processed_data' / 'P12'
            folder.mkdir(parents=True)
            record = {'arr': np.array([[1.], [3.]]), 'mask': np.ones((2, 1)),
                      'extended_static': [1.], 'time': np.array([[0.], [60.]])}
            np.save(folder / 'tsdict_list.npy', np.array([record], dtype=object))
            np.save(folder / 'ts_params.npy', ['GCS'])
            with patch.object(utils, '_data_dir', return_value=temp), \
                 patch.object(utils, 'process_p12data', side_effect=AssertionError('must use cache')):
                data = utils.load_data('P12')
                np.testing.assert_array_equal(data[0]['arr'], [[-1.], [1.]])
                self.assertEqual(utils.load_data_params('P12').tolist(), ['GCS'])

    def test_preprocessing_output_is_repository_relative(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(data_utils, '__file__', str(Path(temp) / 'data/data_utils.py')):
                output = data_utils._processed_path('P12', 'ts_params.npy')
                self.assertEqual(output, Path(temp) / 'data/processed_data/P12/ts_params.npy')
                self.assertTrue(output.parent.is_dir())


if __name__ == '__main__':
    unittest.main()
