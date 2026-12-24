#!/usr/bin/env python3
"""Export a CIC-IDS2017 TCN and its training scaler for C++ inference."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def names(saved, supplied, count, field):
    given = [s.strip() for s in supplied.split(',')] if supplied else None
    if saved is not None and given is not None and list(saved) != given:
        raise ValueError(f'{field} order differs from the checkpoint')
    values = list(saved) if saved is not None else given
    if not values or len(values) != count or len(set(values)) != count:
        raise ValueError(f'Expected {count} distinct names in --{field}, in training order')
    if any(not isinstance(s, str) or not s.strip() or '\x00' in s for s in values):
        raise ValueError(f'Invalid {field} name')
    return values


def read_scaler(args, features):
    if args.stats:
        stats = json.loads(args.stats.read_text(encoding='utf-8'))
        scale = 'scale' if 'scale' in stats else 'std'
        values = [[stats[key][col] for col in features] for key in ('median', 'mean', scale)]
        if 'signed_log' in stats and stats['signed_log'] != (args.preprocessing == 'signed-log'):
            raise ValueError('The selected transformation differs from the saved scaler')
        if 'unknown_category' in stats and scale == 'scale' and args.preprocessing != 'standard':
            raise ValueError('The project main.py scaler uses standardization without signed log')
        median, mean, std = np.asarray(values, dtype=np.float64)
    else:
        # Only use this fallback with the exact raw training split used to fit the scaler.
        frame = pd.read_csv(args.train_csv, usecols=lambda c: c.strip() in features, low_memory=False)
        frame.columns = frame.columns.str.strip()
        if frame.columns.has_duplicates or len(frame) < 2:
            raise ValueError('Check the training CSV column names and row count')
        x = frame[features].apply(pd.to_numeric, errors='raise').astype('float64')
        x = x.replace([np.inf, -np.inf], np.nan)
        median = x.median()
        x = x.fillna(median)
        if args.preprocessing == 'signed-log':
            x = np.sign(x) * np.log1p(np.abs(x))
        mean = x.mean()
        std = x.std(ddof=1 if args.preprocessing == 'signed-log' else 0).replace(0, 1.0)
    result = np.asarray([median, mean, std], dtype=np.float32)
    if result.shape != (3, 8) or not np.isfinite(result).all() or (result[2] <= 0).any():
        raise ValueError('Missing or invalid training statistics')
    return result


def c_array(name, values):
    values = np.asarray(values, dtype=np.float32).ravel()
    if not np.isfinite(values).all():
        raise ValueError(f'Non-finite values in {name}')
    body = ', '.join(f'{v:.9e}f' for v in values)
    return f'static const float {name}[{values.size}] = {{{body}}};'


def load_model(state, mode):
    # Import the training implementation, not a second copy of its forward pass.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import model

    if mode == 'cic':
        if not hasattr(model, 'build_model') or 'blocks.0.layers.1.weight' not in state:
            raise ValueError('Expected the windowed CIC build_model checkpoint. Do not convert net.* weights by renaming them.')
        net = model.build_model('cic', 8, 11)
        layers = {'C1': 'layers.1', 'DS': 'skip'}
        base, head = 'blocks', 'classifier'
    else:
        if 'net.0.conv1.weight' not in state or hasattr(model, 'build_model'):
            raise ValueError('Use the original feature-axis model.py and matching net.* weights')
        net = model.TCN(11, [16, 32], 3, 0.2)
        layers = {'C1': 'conv1', 'C2': 'conv2', 'DS': 'down'}
        base, head = 'net', 'fc'

    net.load_state_dict(state, strict=True)
    net.eval()
    count = sum(p.numel() for p in net.parameters())
    if mode == 'cic' and count != 3019:
        raise ValueError(f'Expected 3019 parameters, found {count}')
    mapping = {f'B{i+1}_{tag}': f'{base}.{i}.{layer}'
               for i in range(2) for tag, layer in layers.items()}
    mapping['FC'] = head
    return net, mapping, count


def export(args):
    import torch

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError('Expected a state_dict or a checkpoint containing state_dict')
    if checkpoint.get('dataset', 'cic') != 'cic':
        raise ValueError('Only CIC-IDS2017 is supported')
    state = checkpoint.get('state_dict', checkpoint.get('model_state_dict', checkpoint))
    features = names(checkpoint.get('features'), args.features, 8, 'features')
    classes = names(checkpoint.get('classes'), args.classes, 11, 'classes')
    net, mapping, count = load_model(state, args.mode)
    median, mean, std = read_scaler(args, features)

    temporal = args.mode == 'cic'
    constants = dict(N_FEAT=8, WIN_LEN=8 if temporal else 1, N_CLASS=11,
                     C1=16, C2=32, KSIZE=3, DIL1=1, DIL2=2,
                     INPUT_CHANNELS=8 if temporal else 1, SEQ_LEN=8,
                     CONVS_PER_BLOCK=1 if temporal else 2, MEAN_POOL=int(not temporal),
                     USE_SIGNED_LOG=int(args.preprocessing == 'signed-log'))
    lines = ['#pragma once', '// Generated by export_weights.py', '']
    lines.extend(f'static const int {k} = {v};' for k, v in constants.items())
    for name, items in [('FEATURE_NAMES', features), ('CLASS_NAMES', classes)]:
        strings = ', '.join(json.dumps(s, ensure_ascii=False) for s in items)
        lines.append(f'static const char* const {name}[{len(items)}] = {{{strings}}};')
    lines.extend([c_array('SCALER_MEDIAN', median), c_array('SCALER_MEAN', mean),
                  c_array('SCALER_STD', std)])
    weights = net.state_dict()
    for tag, layer in mapping.items():
        lines.append(c_array(tag + '_W', weights[layer + '.weight'].numpy()))
        lines.append(c_array(tag + '_B', weights[layer + '.bias'].numpy()))

    # A fixed normalized input checks inference without embedding training records.
    shape = (1, 8, 8) if temporal else (1, 8)
    x = torch.linspace(-1.0, 1.0, int(np.prod(shape))).reshape(shape)
    with torch.inference_mode():
        logits = net(x)
    if tuple(logits.shape) != (1, 11):
        raise ValueError('Unexpected classifier output shape')
    lines.extend([c_array('CHECK_INPUT', x.numpy()), c_array('CHECK_LOGITS', logits.numpy())])
    args.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'{args.out}: {args.mode}, {count} parameters, {args.preprocessing}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--mode', choices=['cic', 'feature-axis'], required=True,
                        help='cic: windowed model; feature-axis: original mean-pooling TCN')
    parser.add_argument('--preprocessing', choices=['signed-log', 'standard'], required=True,
                        help='Use the transformation applied during training')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--stats', type=Path, help='Training JSON with median, mean and scale/std keyed by feature')
    source.add_argument('--train-csv', type=Path, help='Raw training split only, before resampling')
    parser.add_argument('--features', help='Comma-separated feature names in training order')
    parser.add_argument('--classes', help='Comma-separated class names in label order')
    parser.add_argument('--out', type=Path, default=Path('model_weights.h'))
    args = parser.parse_args()
    if args.out.resolve() in {args.checkpoint.resolve(), (args.stats or args.train_csv).resolve()}:
        parser.error('Output cannot overwrite an input file')
    try:
        export(args)
    except (ImportError, ValueError, KeyError, RuntimeError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
