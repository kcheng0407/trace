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
        # (heads, layers, window, feature, hidden, batch, lr_cls, wd_cls, lambda_cls, patience)
        expected = {
            'P12': (8, 2, 3, 16, 128, 64, '1e-4', '1e-4', '5', 3),
            'P19': (8, 1, 9, 32, 512, 256, '1e-3', '1e-3', '5', 3),
            'MIMICIII': (8, 1, 7, 32, 128, 64, '2e-4', '1e-4', '20', 5),
        }
        env = {k: v for k, v in os.environ.items() if not k.startswith('TRACE_')}
        for dataset, (heads, layers, window, feature, hidden, batch, lr, wd, cls, patience) in expected.items():
            with self.subTest(dataset=dataset):
                output = subprocess.check_output(
                    ['bash', str(ROOT / 'ours/scripts/train.sh'), '103'], cwd='/tmp',
                    env={**env, 'DATA': dataset, 'DRY_RUN': '1'}, text=True)
                settings, command = output.splitlines()
                self.assertIn(f'TRACE_HEADS={heads}', settings)
                self.assertIn(f'TRACE_LAYERS={layers}', settings)
                words = shlex.split(command)[2:]
                args = dict(zip(words[::2], words[1::2]))
                for key, value in {'--window_size': str(window), '--feature_dim': str(feature),
                                   '--hidden_size': str(hidden), '--batch_size': str(batch),
                                   '--epochs': '100', '--lr_cls': lr, '--wd_cls': wd,
                                   '--lambda_cls': cls, '--patience': str(patience),
                                   '--seed': '103', '--data': dataset}.items():
                    self.assertEqual(args[key], value)

    def test_train_only_normalisation_uses_training_statistics(self):
        rng = np.random.default_rng(0)
        records = [{'arr': rng.normal(size=(4, 2)), 'mask': np.ones((4, 2)), 'label': i % 2,
                    'static': [0], 'extended_static': [0.], 'time': np.zeros((4, 1))}
                   for i in range(40)]
        train, _, _ = utils.get_data_split(records)
        keep = [any(r is t for t in train) for r in records]
        out = utils.z_score_normalize(records, stat_mask=keep)
        pooled = np.concatenate([o['arr'] for o, k in zip(out, keep) if k])
        np.testing.assert_allclose(pooled.mean(0), 0, atol=1e-12)
        np.testing.assert_allclose(pooled.std(0), 1, atol=1e-12)
        everyone = np.concatenate([o['arr'] for o in out])
        self.assertGreater(np.abs(everyone.mean(0)).max(), 1e-6)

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
