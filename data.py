"""Load, clean and split BCCC-CIC-IDS2017 flows (pandas >= 2.0).

Build windows within each (source_file, label, split) group. Exclude METADATA
from the model inputs.
"""

import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


CLASSES = ('Benign', 'Botnet ARES', 'DDoS LOIT', 'DoS GoldenEye', 'DoS Hulk',
           'DoS Slowhttptest', 'DoS Slowloris', 'FTP-Patator', 'Port Scan',
           'SSH-Patator', 'WebAttack', 'Heartbleed')
METADATA = ('source_file', 'timestamp', 'label', 'split')


def _key(value):
    return re.sub(r'[^a-z0-9]', '', str(value).lower())


def _column(df, explicit, aliases):
    if explicit is not None:
        if explicit not in df:
            raise ValueError(f'Missing column: {explicit}')
        return explicit
    matches = [c for c in df if _key(c) in aliases]
    if len(matches) > 1:
        raise ValueError(f'Ambiguous columns {matches}; specify the column explicitly')
    return matches[0] if matches else None


def _csv_sources(path):
    if path.is_dir():
        for file in sorted(path.rglob('*')):
            if file.is_file() and file.suffix.lower() == '.csv':
                yield file.relative_to(path).as_posix(), file
    elif path.suffix.lower() == '.zip':
        with ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.lower().endswith('.csv'):
                    with archive.open(name) as stream:
                        yield name, stream
    elif path.suffix.lower() == '.csv':
        yield path.name, path
    else:
        raise ValueError('Expected a CSV file, directory or ZIP archive')


def _parse_times(values, name, unit, date_format):
    if unit:
        times = pd.to_datetime(pd.to_numeric(values), unit=unit, utc=True)
    else:
        if pd.api.types.is_numeric_dtype(values) and not date_format:
            raise ValueError(f'{name}: specify timestamp_unit for numeric times')
        times = pd.to_datetime(values.astype('string'), format=date_format or 'ISO8601', utc=True)

    if times.isna().any():
        raise ValueError(f'{name}: missing flow start times')
    return times


def _map_labels(labels, name, names):
    if labels.isna().any():
        raise ValueError(f'{name}: missing labels')

    mapping = {label: names.get(_key(label)) for label in labels.unique()}
    unknown = [label for label, target in mapping.items() if target is None]
    if unknown:
        raise ValueError(f'{name}: supply label_map or file_labels for {unknown[:5]}')
    return labels.map(mapping)


def load_cicids(
    data_path: str, *, timestamp_col=None, label_col=None, label_map=None,
    file_labels=None, timestamp_format=None, timestamp_unit=None,
) -> pd.DataFrame:
    """Read a CSV, a directory or a ZIP. File keys are relative POSIX paths.

    Use file_labels for unlabelled files and label_map for nonstandard labels.
    Set timestamp_unit for numeric epochs or timestamp_format for non-ISO dates.
    """
    if timestamp_unit and timestamp_format:
        raise ValueError('Choose timestamp_unit or timestamp_format, not both')
    names = {_key(c): c for c in CLASSES}
    for raw, target in (label_map or {}).items():
        if target not in CLASSES:
            raise ValueError(f'Unknown target class: {target}')
        names[_key(raw)] = target

    frames = []
    for name, stream in _csv_sources(Path(data_path)):
        df = pd.read_csv(stream, low_memory=False, encoding='utf-8-sig')
        df.columns = df.columns.str.strip()
        if not df.columns.is_unique or {'source_file', 'split'} & set(df):
            raise ValueError(f'{name}: duplicate or reserved column names')

        time_col = _column(df, timestamp_col, {
            'timestamp', 'flowstarttime', 'flowstarttimestamp',
            'starttime', 'flowstart', 'flowstarttimems',
        })
        class_col = _column(df, label_col, {'label', 'class', 'attacklabel', 'attacktype'})
        if time_col is None or time_col == class_col:
            raise ValueError(f'{name}: specify a distinct flow start timestamp_col')
        if 'timestamp' in df and time_col != 'timestamp':
            raise ValueError(f'{name}: conflicting timestamp column')
        if 'label' in df and class_col != 'label':
            raise ValueError(f'{name}: conflicting label column')

        if class_col is None:
            label = (file_labels or {}).get(name, Path(name).stem)
            labels = pd.Series(label, index=df.index)
        else:
            labels = df.pop(class_col)

        df['timestamp'] = _parse_times(df.pop(time_col), name, timestamp_unit, timestamp_format)
        df['label'] = _map_labels(labels, name, names)
        df['source_file'] = name
        if frames and set(df) != set(frames[0]):
            raise ValueError(f'{name}: inconsistent CSV schema')
        frames.append(df)

    if not any(len(frame) for frame in frames):
        raise ValueError('No CSV records found')
    return pd.concat(frames, ignore_index=True)


def clean_data(df: pd.DataFrame, *, min_class_size: int = 100) -> tuple[pd.DataFrame, dict]:
    """Deduplicate parsed records globally, then apply the class-size threshold.

    The generated file path is not a flow field. Retain the first occurrence.
    Imputation and scaling must be fitted later on training data only.
    """
    if 'label' not in df or df['label'].isna().any() or 'split' in df:
        raise ValueError('Expected labelled records before splitting')
    if min_class_size < 1:
        raise ValueError('min_class_size must be positive')
    data = df.replace([np.inf, -np.inf], np.nan)
    duplicates = data.duplicated(subset=[c for c in data if c != 'source_file'])
    counts = data.loc[~duplicates, 'label'].value_counts()
    excluded = counts[counts < min_class_size].to_dict()
    keep = ~duplicates & ~data['label'].isin(excluded)
    result = data.loc[keep].reset_index(drop=True)
    stats = {
        'rows_before': len(df),
        'duplicates_removed': int(duplicates.sum()),
        'excluded_classes': excluded,
        'rows_after': len(result),
    }
    return result, stats


def chronological_split(df: pd.DataFrame, train_ratio: float = 0.70,
                        val_ratio: float = 0.15) -> pd.DataFrame:
    """Split each file/class group in time order, keeping equal timestamps together."""
    if not (train_ratio > 0 and val_ratio > 0 and train_ratio + val_ratio < 1):
        raise ValueError('All three partition ratios must be positive')
    keys = ['source_file', 'label']
    if df.empty or 'split' in df or df[keys + ['timestamp']].isna().any().any():
        raise ValueError('Expected non-empty unsplit data with complete group keys and times')
    if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
        raise TypeError('Parse timestamp as datetime before splitting')
    out = df.sort_values(keys + ['timestamp'], kind='stable', ignore_index=True)
    codes = np.empty(len(out), dtype=np.int8)
    times = out['timestamp'].to_numpy(dtype='datetime64[ns]')

    for group, rows in out.groupby(keys, sort=False, observed=True).indices.items():
        group_times = times[rows]
        boundaries = np.flatnonzero(group_times[1:] != group_times[:-1]) + 1
        if len(boundaries) < 2:
            raise ValueError(f'{group}: fewer than three distinct timestamps')

        # Leave at least one timestamp for validation and one for testing.
        train_target = len(rows) * train_ratio
        val_target = len(rows) * (train_ratio + val_ratio)
        train_end = boundaries[np.abs(boundaries[:-1] - train_target).argmin()]
        remaining = boundaries[boundaries > train_end]
        val_end = remaining[np.abs(remaining - val_target).argmin()]

        codes[rows[:train_end]] = 0
        codes[rows[train_end:val_end]] = 1
        codes[rows[val_end:]] = 2

    out['split'] = pd.Categorical.from_codes(codes, ['train', 'val', 'test'], ordered=True)
    return out
