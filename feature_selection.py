"""IG-ACO feature selection for preprocessed, record-level data."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def _sample_rows(y, limit, seed):
    rows = np.arange(len(y))
    if len(rows) <= limit:
        return rows
    sample, _ = train_test_split(rows, train_size=limit, stratify=y, random_state=seed)
    return sample


def _quantile_bins(X):
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError('Expected a finite numeric feature matrix')

    bins = np.empty(X.shape, dtype=np.int32)
    for j, values in enumerate(X.T):
        # Repeated quantiles are common in flow counters with many zeros.
        edges = np.unique(np.quantile(values, np.arange(1, 16) / 16))
        bins[:, j] = np.searchsorted(edges, values)
    return bins


def _mutual_info(x, y):
    """Mutual information in bits for two integer-coded columns."""
    width = int(y.max()) + 1
    counts = np.bincount(x * width + y, minlength=(int(x.max()) + 1) * width)
    joint = counts.reshape(-1, width) / len(x)
    independent = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    used = joint > 0
    return float(np.sum(joint[used] * np.log2(joint[used] / independent[used])))


def _information_gain(bins, y):
    labels, _ = pd.factorize(y)
    if not len(labels) or len(labels) != len(bins) or (labels < 0).any():
        raise ValueError('Each training row needs a label')
    return np.array([max(0.0, _mutual_info(column, labels)) for column in bins.T])


def calculate_information_gain(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute IG on the supplied training sample."""
    return _information_gain(_quantile_bins(np.asarray(X, dtype=float)), np.asarray(y))


def run_aco(info_gain, evaluate, n_select=8, n_ants=20, n_iterations=500,
            patience=100, seed=42):
    """Search unique subsets. Each evaluation returns accuracy and mean pairwise MI."""
    gain = np.asarray(info_gain, dtype=float)
    if gain.ndim != 1 or not np.isfinite(gain).all() or (gain < 0).any():
        raise ValueError('Expected a vector of finite, nonnegative IG scores')
    if not 1 <= n_select <= len(gain) or min(n_ants, n_iterations, patience) < 1:
        raise ValueError('Invalid subset size or search limits')
    if np.count_nonzero(gain) < n_select:
        raise ValueError('Too few features with positive IG for the requested subset')

    rng = np.random.default_rng(seed)
    pheromone = np.ones(len(gain))
    heuristic = (gain / gain.max()) ** 2
    scores = {}
    best = None
    stale = 0

    for iteration in range(1, n_iterations + 1):
        weights = pheromone * heuristic
        probabilities = weights / weights.sum()
        colony = []
        for _ in range(n_ants):
            indices = rng.choice(len(gain), n_select, replace=False, p=probabilities)
            subset = tuple(sorted(indices.tolist()))
            colony.append(subset)
            if subset not in scores:
                accuracy, redundancy = evaluate(subset)
                scores[subset] = {
                    'accuracy': accuracy,
                    'mean_mi': redundancy,
                    'fitness': accuracy - 0.5 * redundancy,
                }

        winner = max(colony, key=lambda s: scores[s]['fitness'])
        if best is None or scores[winner]['fitness'] > scores[best]['fitness']:
            best = winner
            stale = 0
        else:
            stale += 1

        pheromone *= 0.9
        for subset in (winner, best):
            pheromone[list(subset)] += scores[subset]['fitness']
        np.clip(pheromone, 0.01, 5.0, out=pheromone)
        if stale >= patience:
            break

    ranking = sorted(scores, key=lambda s: scores[s]['fitness'], reverse=True)
    top = [(subset, scores[subset]) for subset in ranking[:10]]
    return list(best), top, iteration, len(scores)


def select_features(train_df: pd.DataFrame, feature_columns, label_column='label',
                    n_select=8, *, val_df=None, seed=42, n_ants=20,
                    n_iterations=500, patience=100):
    """Pass separate train/validation frames or one frame with a split column."""
    columns = list(feature_columns)
    reserved = {'timestamp', 'source_file', 'label', '_label', 'split', label_column}
    if reserved.intersection(columns) or len(set(columns)) != len(columns):
        raise ValueError('Remove metadata, labels and repeated feature names')

    if val_df is None:
        if 'split' not in train_df:
            raise ValueError('Provide val_df or a frame with train and val splits')
        val_df = train_df.loc[train_df['split'] == 'val']
        train_df = train_df.loc[train_df['split'] == 'train']
    if train_df is val_df:
        raise ValueError('Training and validation data must be separate')
    for frame, part in ((train_df, 'train'), (val_df, 'val')):
        if frame.empty or frame[label_column].isna().any():
            raise ValueError(f'Empty {part} data or missing labels')
        if 'split' in frame and not frame['split'].eq(part).fillna(False).all():
            raise ValueError(f'Unexpected rows in the {part} partition')

    y = train_df[label_column].to_numpy()
    ig_rows = _sample_rows(y, 200_000, seed)
    sample = train_df.iloc[ig_rows][columns].to_numpy(dtype=float)
    bins = _quantile_bins(sample)
    gain = _information_gain(bins, y[ig_rows])
    rng = np.random.default_rng(seed)
    mi_rows = rng.choice(len(bins), min(30_000, len(bins)), replace=False)
    mi_data = bins[mi_rows]
    pair_scores = {}

    tree_rows = _sample_rows(y, 50_000, seed)
    X_train = train_df.iloc[tree_rows][columns].to_numpy(dtype=np.float32)
    y_train = y[tree_rows]
    X_val = val_df[columns].to_numpy(dtype=np.float32)
    y_val = val_df[label_column].to_numpy()
    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError('Impute missing values using training statistics first')

    def evaluate(subset):
        tree = DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=seed)
        tree.fit(X_train[:, subset], y_train)
        accuracy = float(tree.score(X_val[:, subset], y_val))

        # Different ants often revisit the same feature pairs.
        penalties = []
        for i, j in combinations(subset, 2):
            if (i, j) not in pair_scores:
                pair_scores[i, j] = _mutual_info(mi_data[:, i], mi_data[:, j])
            penalties.append(pair_scores[i, j])
        return accuracy, float(np.mean(penalties)) if penalties else 0.0

    best, top, iterations, evaluated = run_aco(
        gain, evaluate, n_select, n_ants, n_iterations, patience, seed
    )
    selected = [columns[i] for i in best]
    info = {
        'seed': seed,
        'n_selected': len(selected),
        'selected_features': selected,
        'information_gain': dict(zip(columns, gain.tolist())),
        'iterations': iterations,
        'unique_subsets': evaluated,
        'top_subsets': [
            {'features': [columns[i] for i in subset], **metrics}
            for subset, metrics in top
        ],
    }
    return selected, info
