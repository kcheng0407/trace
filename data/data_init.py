"""Preprocess only the requested datasets, e.g. python -m data.data_init P12."""
import argparse
from pathlib import Path
from data.data_utils import process_p12data, process_p19data, process_mimiciii


def data_processing(datasets):
    process_func_map = {
        'P12': process_p12data,
        'P19': process_p19data,
        'MIMICIII': process_mimiciii,
    }
    for data_name in datasets:
        data_path = Path(__file__).resolve().parent / 'rawdata' / data_name
        processed_data = process_func_map[data_name](str(data_path))
        print('parsed data:', len(processed_data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=['P12', 'P19', 'MIMICIII'])
    data_processing(parser.parse_args().datasets)
    print('done')
