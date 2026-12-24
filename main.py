"""Run IG-ACO and a record-window TCN. See MAIN_GUIDE.md for input formats."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

from data import clean_data, chronological_split, load_cicids
from feature_selection import select_features


# Window length, expected classes and candidate feature count.
DATASETS = {'nsl': (16, 5, 40), 'edge': (1, 15, 47), 'cic': (8, 11, 113)}
NSL_COLUMNS = '''duration protocol_type service flag src_bytes dst_bytes land
wrong_fragment urgent hot num_failed_logins logged_in num_compromised root_shell
su_attempted num_root num_file_creations num_shells num_access_files num_outbound_cmds
is_host_login is_guest_login count srv_count serror_rate srv_serror_rate rerror_rate
srv_rerror_rate same_srv_rate diff_srv_rate srv_diff_host_rate dst_host_count
dst_host_srv_count dst_host_same_srv_rate dst_host_diff_srv_rate dst_host_same_src_port_rate
dst_host_srv_diff_host_rate dst_host_serror_rate dst_host_srv_serror_rate
 dst_host_rerror_rate dst_host_srv_rerror_rate'''.split()
NSL_GROUPS = {
    'Normal': 'normal',
    'DoS': 'apache2 back land mailbomb neptune pod processtable smurf teardrop udpstorm',
    'Probe': 'ipsweep mscan nmap portsweep saint satan',
    'R2L': ('ftp_write guess_passwd imap multihop named phf sendmail snmpgetattack '
            'snmpguess spy warezclient warezmaster xlock xsnoop worm'),
    'U2R': 'buffer_overflow loadmodule perl ps rootkit sqlattack xterm httptunnel',
}


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, default='nsl')
    parser.add_argument('--raw_dir', type=Path, help='NSL directory, Edge CSV/ZIP, or CIC CSV directory/ZIP')
    parser.add_argument('--schema', type=Path, help='JSON column manifest for Edge or CIC')
    parser.add_argument('--out_dir', type=Path, default=Path('results'))
    parser.add_argument('--first_seed', type=int, default=42)
    parser.add_argument('--split_seed', type=int, default=42)
    parser.add_argument('--n_seeds', type=int, default=10)
    parser.add_argument('--k', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--max_windows_per_class', type=int, default=20_000)
    parser.add_argument('--no_plot', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='One short run on reduced partitions')
    parser.add_argument('--check_data', action='store_true', help='Validate inputs without training')
    args = parser.parse_args(argv)
    if args.dataset != 'nsl' and not args.schema:
        parser.error('Edge and CIC require --schema')
    args.raw_dir = args.raw_dir or Path('datasets') / args.dataset
    args.n_ants, args.n_iterations = 20, 500
    if args.smoke:
        args.n_seeds, args.epochs, args.n_ants, args.n_iterations = 1, 2, 3, 2
    if min(args.k, args.n_seeds, args.epochs, args.batch_size, args.patience,
           args.max_windows_per_class) < 1 or not 0 < args.lr < np.inf:
        parser.error('Counts and learning rate must be positive')
    if min(args.first_seed, args.split_seed) < 0:
        parser.error('Seeds cannot be negative')
    return args


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding='utf-8')


def read_nsl(path):
    df = pd.read_csv(path, header=None)
    if df.shape[1] != 43:
        raise ValueError(f'{path}: expected 41 features, attack name and difficulty')
    df.columns = NSL_COLUMNS + ['attack', 'difficulty']
    names = {attack: group for group, attacks in NSL_GROUPS.items() for attack in attacks.split()}
    attacks = df.pop('attack').str.strip().str.lower().str.rstrip('.')
    df['label'] = attacks.map(names)
    if df.label.isna().any():
        raise ValueError(f'Unknown NSL labels: {attacks[df.label.isna()].unique()}')
    return df.drop(columns='difficulty')


def split_records(df, seed):
    # Restore file order before building windows within each partition.
    train, rest = train_test_split(np.arange(len(df)), test_size=0.30,
                                   stratify=df.label, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, random_state=seed,
                                 stratify=df.label.iloc[rest])
    return {key: df.iloc[np.sort(rows)].reset_index(drop=True)
            for key, rows in [('train', train), ('val', val), ('holdout', test)]}


def read_edge(path, schema):
    label = schema.get('label', 'Attack_type')
    columns = schema['features']
    if label in columns or any(c.lower() in {'attack_label', 'attack_type'} for c in columns):
        raise ValueError('Remove both attack indicators from the Edge predictors')
    numeric = [c for c in columns if c not in schema.get('categorical', [])]
    checks = schema.get('numeric_checks', numeric)
    needed = list(dict.fromkeys(columns + checks + [label]))
    df = pd.read_csv(path, usecols=needed, low_memory=False)
    valid = np.ones(len(df), dtype=bool)
    for col in checks:
        values = pd.to_numeric(df[col], errors='coerce')
        valid &= ~(values.isna() & df[col].notna()).to_numpy()
        df[col] = values
    stats = {'rows_before': len(df), 'malformed': int((~valid).sum())}
    df = df.loc[valid, columns + [label]].rename(columns={label: 'label'})
    if df.label.isna().any():
        raise ValueError('Missing Edge labels')
    df['label'] = df.label.astype(str).str.strip()
    return df, stats


def load_data(args):
    schema = json.loads(args.schema.read_text(encoding='utf-8')) if args.schema else {}
    length, expected_classes, expected_features = DATASETS[args.dataset]
    stats = {}
    if args.dataset == 'nsl':
        train = read_nsl(args.raw_dir / 'KDDTrain+.txt')
        official = read_nsl(args.raw_dir / 'KDDTest+.txt')
        if not args.smoke and (len(train), len(official)) != (125973, 22544):
            raise ValueError('Unexpected NSL-KDD file sizes; check the input files')
        parts = split_records(train, args.split_seed)
        parts['kddtest_plus'] = official
        if parts['train'].num_outbound_cmds.nunique() != 1:
            raise ValueError('Expected constant num_outbound_cmds in training')
        columns = [c for c in NSL_COLUMNS if c != 'num_outbound_cmds']
        categorical = ['protocol_type', 'service', 'flag']
        classes = list(NSL_GROUPS)
    else:
        columns = schema['features']
        categorical = schema.get('categorical', [])
        reserved = {'label', '_label', 'split', 'timestamp', 'source_file', 'y'}
        if reserved.intersection(columns) or len(set(columns)) != len(columns):
            raise ValueError('Remove duplicate features, labels and metadata from the schema')
        if args.dataset == 'edge':
            df, stats = read_edge(args.raw_dir, schema)
            parts = split_records(df, args.split_seed)
        else:
            raw = load_cicids(args.raw_dir, **schema.get('loader', {}))
            df, stats = clean_data(raw)
            del raw
            ordered = chronological_split(df)
            parts = {name: group.reset_index(drop=True) for name, group in
                     ordered.groupby('split', observed=True, sort=False)}
        normal = schema.get('normal', 'Benign' if args.dataset == 'cic' else 'Normal')
        labels = set(parts['train'].label)
        if normal not in labels:
            raise ValueError('Set normal in the schema to the exact benign label')
        classes = [normal] + sorted(labels - {normal})

    if len(columns) != expected_features or len(classes) != expected_classes:
        raise ValueError(f'Found {len(columns)} features and {len(classes)} classes; '
                         f'expected {expected_features} and {expected_classes}')
    if not set(categorical).issubset(columns) or args.k > len(columns):
        raise ValueError('Check categorical columns and subset size')
    for name, frame in parts.items():
        if not set(frame.label).issubset(classes):
            raise ValueError(f'Unknown labels in {name}')
        if args.smoke:
            # Preserve contiguous rows, including short CIC groups where possible.
            limit = 8000 if name == 'train' else 3000
            if args.dataset == 'cic':
                groups = frame.groupby(['source_file', 'label'], sort=False)
                frame = groups.head(max(length, limit // groups.ngroups))
            else:
                frame = frame.head(limit)
            parts[name] = frame.reset_index(drop=True)
    return parts, columns, categorical, classes, stats


def preprocess(parts, columns, categorical):
    train = parts['train']
    mappings = {}
    if categorical:
        encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        encoder.fit(train[categorical].astype(str))
        mappings = {c: levels.tolist() for c, levels in zip(categorical, encoder.categories_)}
        for frame in parts.values():
            frame[categorical] = encoder.transform(frame[categorical].astype(str))

    medians, means, scales = {}, {}, {}
    for col in columns:
        for frame in parts.values():
            frame[col] = pd.to_numeric(frame[col], errors='raise').replace([np.inf, -np.inf], np.nan)
        median = float(train[col].median())
        if not np.isfinite(median):
            raise ValueError(f'No finite training values for {col}')
        values = train[col].fillna(median)
        mean, scale = float(values.mean()), float(values.std(ddof=0)) or 1.0
        medians[col], means[col], scales[col] = median, mean, scale
        for frame in parts.values():
            frame[col] = ((frame[col].fillna(median) - mean) / scale).astype('float32')
    return {'categories': mappings, 'unknown_category': -1, 'median': medians,
            'mean': means, 'scale': scales}


def window_ends(frame, dataset):
    length = DATASETS[dataset][0]
    if dataset == 'cic':
        positions = frame.groupby(['source_file', 'label'], sort=False).cumcount()
        return np.flatnonzero(positions.to_numpy() >= length - 1)
    return np.arange(length - 1, len(frame))


def build_model(dataset, k, n_classes):
    from torch import nn

    class ResidualBlock(nn.Module):
        def __init__(self, inputs, outputs, dilation):
            super().__init__()
            self.skip = nn.Conv1d(inputs, outputs, 1)
            layers = []
            for i in range(1 if dataset == 'cic' else 2):
                layers.extend([
                    nn.ConstantPad1d((2 * dilation, 0), 0),
                    nn.Conv1d(inputs if i == 0 else outputs, outputs, 3, dilation=dilation),
                    nn.ReLU(), nn.Dropout(0.2),
                ])
            self.layers = nn.Sequential(*layers)

        def forward(self, x):
            return (self.layers(x) + self.skip(x)).relu()

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.Sequential(ResidualBlock(k, 16, 1), ResidualBlock(16, 32, 2))
            self.classifier = nn.Linear(32, n_classes)

        def forward(self, x):
            return self.classifier(self.blocks(x)[:, :, -1])

    return TCN()


def run_seed(args, seed, parts, columns, classes, ends, output, device):
    import torch

    output.mkdir()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    selected, info = select_features(parts['train'], columns, val_df=parts['val'],
                                     n_select=args.k, seed=seed, n_ants=args.n_ants,
                                     n_iterations=args.n_iterations)
    save_json(output / 'selection.json', info)
    length = DATASETS[args.dataset][0]
    offsets = torch.arange(1 - length, 1)
    labels = {label: i for i, label in enumerate(classes)}
    data = {}
    for name, frame in parts.items():
        x = torch.from_numpy(frame[selected].to_numpy(dtype=np.float32))
        y = frame.label.map(labels).to_numpy(dtype=np.int64)[ends[name]]
        data[name] = x, torch.from_numpy(y)

    model = build_model(args.dataset, args.k, len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()
    train_y = data['train'][1].numpy()
    by_class = [np.flatnonzero(train_y == i) for i in range(len(classes))]

    def epoch(name, rows=None):
        training = name == 'train'
        model.train(training)
        x, y = data[name]
        if rows is None:
            rows = np.arange(len(y))
        total_loss, predictions = 0.0, []
        with torch.set_grad_enabled(training):
            for start in range(0, len(rows), args.batch_size):
                batch = rows[start:start + args.batch_size]
                # Gather only this batch, not all overlapping windows.
                last = torch.from_numpy(ends[name][batch])
                inputs = x[last[:, None] + offsets].transpose(1, 2).to(device)
                targets = y[batch].to(device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = criterion(logits, targets)
                if training:
                    loss.backward()
                    optimizer.step()
                total_loss += loss.item() * len(batch)
                predictions.append(logits.detach().argmax(1).cpu().numpy())
        pred = np.concatenate(predictions)
        return total_loss / len(rows), float(np.mean(pred == y.numpy()[rows])), pred

    best_loss, history = np.inf, []
    checkpoint = output / 'best.pt'
    for number in range(1, args.epochs + 1):
        rows = np.concatenate([rng.permutation(group)[:args.max_windows_per_class]
                               for group in by_class])
        rng.shuffle(rows)
        train_loss, train_acc, _ = epoch('train', rows)
        val_loss, val_acc, _ = epoch('val')
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError('Non-finite training or validation loss')
        history.append(dict(epoch=number, train_loss=train_loss, train_accuracy=train_acc,
                            val_loss=val_loss, val_accuracy=val_acc))
        pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
        print(f'Seed {seed}, epoch {number}: validation loss {val_loss:.5f}', flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, number
            torch.save({'state_dict': model.state_dict(), 'epoch': number, 'features': selected,
                        'classes': classes, 'dataset': args.dataset}, checkpoint)
        elif number - best_epoch >= args.patience:
            break

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved['state_dict'])
    results = {}
    for name in parts:
        if name in ('train', 'val'):
            continue
        _, _, predicted = epoch(name)
        results[name] = evaluate(data[name][1].numpy(), predicted, classes)
    return selected, results


def evaluate(actual, predicted, classes):
    labels = np.arange(len(classes))
    cm = confusion_matrix(actual, predicted, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0)
    # Class zero is normal. A wrong attack family still counts as detection.
    attacks = cm[1:].sum()
    normal = cm[0].sum()
    metrics = {'acc': cm.trace() / cm.sum(), 'macro_f1': f1.mean(),
               'weighted_f1': np.average(f1, weights=support),
               'DR': cm[1:, 1:].sum() / attacks if attacks else np.nan,
               'FAR': cm[0, 1:].sum() / normal if normal else np.nan}
    per_class = pd.DataFrame({'class': classes, 'support': support,
                              'precision': precision, 'recall': recall, 'f1': f1})
    return metrics, per_class, cm


def report(path, runs, classes, plot):
    path.mkdir(exist_ok=True)
    scores = pd.DataFrame([dict(seed=s, **r[0]) for s, r in runs.items()]).set_index('seed')
    scores.to_csv(path / 'results_per_seed.csv')
    summary = scores.agg(['mean', 'std', 'count']).T.rename(columns={'std': 'sd'})
    summary.to_csv(path / 'summary_test.csv', index_label='metric')
    details = pd.concat([r[1].assign(seed=s) for s, r in runs.items()], ignore_index=True)
    details.to_csv(path / 'per_class_per_seed.csv', index=False)
    grouped = details.groupby('class', sort=False)
    table = grouped[['precision', 'recall', 'f1']].agg(['mean', 'std'])
    table.columns = [f"{c}_{'sd' if stat == 'std' else stat}" for c, stat in table.columns]
    table.insert(0, 'support', grouped.support.first())
    table.to_csv(path / 'per_class_test.csv')
    pooled = np.sum([r[2] for r in runs.values()], axis=0)
    pd.DataFrame(pooled, index=classes, columns=classes).to_csv(path / 'pooled_confusion_test.csv')
    if plot:
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        fig, ax = plt.subplots(figsize=(12, 10))
        ConfusionMatrixDisplay(pooled, display_labels=classes).plot(
            ax=ax, xticks_rotation=90, values_format='d', colorbar=False)
        ax.set_title(f'{path.name}: pooled counts across {len(runs)} runs')
        fig.tight_layout()
        fig.savefig(path / 'confusion_matrix.png', dpi=160)
        plt.close(fig)
    print(path.name, summary, sep='\n')


def main(argv=None):
    args = arguments(argv)
    parts, columns, categorical, classes, stats = load_data(args)
    ends = {name: window_ends(frame, args.dataset) for name, frame in parts.items()}
    for name, frame in parts.items():
        if not len(ends[name]):
            raise ValueError(f'No complete windows in {name}')
        print(f'{name}: {len(frame)} records, {len(ends[name])} windows')
        print(frame.label.iloc[ends[name]].value_counts().to_dict())
    print('Cleaning:', stats)
    preprocessing = preprocess(parts, columns, categorical)
    if args.check_data:
        return

    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mode = 'smoke' if args.smoke else 'full'
    root = args.out_dir / args.dataset / mode
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'{root} is not empty. Choose a new --out_dir.')
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / 'config.json', {**vars(args), 'device': device, 'classes': classes,
              'features': columns, 'cleaning': stats, 'torch': str(torch.__version__),
              'window_length': DATASETS[args.dataset][0]})
    if args.schema:
        save_json(root / 'schema.json', json.loads(args.schema.read_text(encoding='utf-8')))
    save_json(root / 'preprocessing.json', preprocessing)
    selections, results = {}, {}
    for seed in range(args.first_seed, args.first_seed + args.n_seeds):
        features, scores = run_seed(args, seed, parts, columns, classes, ends,
                                    root / f'seed_{seed}', device)
        selections[seed] = features
        save_json(root / 'selected_features.json', selections)
        for name, result in scores.items():
            results.setdefault(name, {})[seed] = result
            report(root / name, results[name], classes, plot=False)
    counts = Counter(f for subset in selections.values() for f in subset)
    pd.DataFrame(counts.most_common(), columns=['feature', 'times_selected']).to_csv(
        root / 'feature_selection_frequency.csv', index=False)
    if not args.no_plot:
        for name, runs in results.items():
            report(root / name, runs, classes, plot=True)
    print(f'Outputs: {root}')


if __name__ == '__main__':
    main()
