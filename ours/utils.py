import logging
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
import copy
from collections import Counter

_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.join(_this_dir, '..')
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

from data.data_utils import *


def _data_dir():
    return os.path.join(_parent_dir, 'data')


def load_data(data):
    base = _data_dir()
    candidates = [os.path.join(base, data, 'tsdict_list.npy'),
                  os.path.join(base, 'processed_data', data, 'tsdict_list.npy')]
    cached = next((path for path in candidates if os.path.isfile(path)), None)
    if cached is None:
        raw_path = os.path.join(base, 'rawdata', data)
        process_func = {
            'P12': process_p12data,
            'P19': process_p19data,
            'MIMICIII': process_mimiciii
        }[data]
        processed_data = process_func(raw_path)
    else:
        processed_data = np.load(cached, allow_pickle=True)

    if os.environ.get('TRACE_ZSCORE', 'all').lower() == 'train':
        # Statistics from the training split only. The split is deterministic and
        # does not depend on the values, so it is the same split as in training.
        train, _, _ = get_data_split(processed_data)
        train_ids = {id(b) for b in train}
        stat_mask = [id(b) in train_ids for b in processed_data]
        return z_score_normalize(processed_data, stat_mask=stat_mask)
    return z_score_normalize(processed_data)


def load_data_params(data):
    for path in [os.path.join(_data_dir(), data, 'ts_params.npy'),
                 os.path.join(_data_dir(), 'processed_data', data, 'ts_params.npy')]:
        if os.path.isfile(path):
            return np.load(path, allow_pickle=True)
    raise FileNotFoundError(f'No ts_params.npy for {data}; preprocess that dataset first.')


def get_data_split(data):
    labels = np.array([b['label'] for b in data])
    static = np.array([b['static'] for b in data])
    mask = [x in (0, 1) for x in static[0]]
    static_selected = static[:, mask]

    static_str = ["_".join(map(str, s)) for s in static_selected]
    combined = np.array([f"{s}_{l}" for s, l in zip(static_str, labels)])

    def is_valid_stratify(y, min_count=2):
        counts = Counter(y)
        return all(v >= min_count for v in counts.values())

    if is_valid_stratify(combined):
        stratify_main = combined
    else:
        stratify_main = labels

    train, temp, strat_train, strat_temp = train_test_split(
        data, stratify_main, test_size=0.2, random_state=0, stratify=stratify_main
    )

    if is_valid_stratify(strat_temp):
        stratify_temp = strat_temp
    else:
        stratify_temp = [b['label'] for b in temp]

    test, val = train_test_split(
        temp, test_size=0.5, random_state=0, stratify=stratify_temp
    )

    return train, val, test


def get_logger(logpath, displaying=True, saving=True):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if saving:
        file_handler = logging.FileHandler(logpath, mode='w')
        file_handler.setLevel(logging.INFO)
        logger.addHandler(file_handler)
    if displaying:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        logger.addHandler(console_handler)
    return logger


def z_score_normalize(orig_data, stat_mask=None):
    """Per-variable z-score of the observed entries.

    The statistics are computed over every patient (default, the convention of
    the released GARLIC loader) or, with stat_mask, over the selected patients
    only (TRACE_ZSCORE=train), and are then applied to every patient.
    """
    batch = copy.deepcopy(orig_data)
    D = batch[0]['arr'].shape[1]
    D_1 = len(batch[0]['extended_static'])
    stat_batch = batch if stat_mask is None else [b for b, keep in zip(batch, stat_mask) if keep]

    for i in range(D):
        data = np.concatenate([b['arr'][b['mask'][:, i] == 1, i] for b in stat_batch])
        if len(data) > 0:
            mean_value = np.mean(data)
            std_value = np.std(data)
            for b in batch:
                m = b['mask'][:, i] == 1
                if std_value != 0:
                    b['arr'][m, i] = (b['arr'][m, i] - mean_value) / std_value
                else:
                    b['arr'][m, i] = b['arr'][m, i] - mean_value

    for i in range(D_1):
        for b in batch:
            b['extended_static'][i] = np.nan_to_num(b['extended_static'][i], nan=0)
    for b in batch:
        b['time'] = np.nan_to_num(b['time'], nan=0)

    return batch
