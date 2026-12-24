"""Train the TCN and restore the epoch with the best validation macro-F1."""

import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import model as models


def _sample_epoch(groups, rng, cap=20_000):
    rows = [rng.choice(g, cap, replace=False) if len(g) > cap else g for g in groups]
    rows = np.concatenate(rows)
    rng.shuffle(rows)
    return rows


def _dataset(X, y, n_cls):
    x = torch.as_tensor(X, dtype=torch.float32)
    labels = torch.as_tensor(y)
    if labels.shape != (len(x),) or not len(x):
        raise ValueError('Expected one label per input and a nonempty split')
    if not torch.equal(labels, labels.long()) or labels.min() < 0 or labels.max() >= n_cls:
        raise ValueError('Labels must be integer class indices starting at zero')
    return TensorDataset(x, labels.long())


@torch.no_grad()
def _validate(model, loader, loss_fn, device):
    model.eval()
    total = 0.0
    predictions = []
    for xb, yb in loader:
        logits = model(xb.to(device))
        total += loss_fn(logits, yb.to(device)).item() * len(yb)
        predictions.append(logits.argmax(1).cpu())
    return total / len(loader.dataset), torch.cat(predictions).numpy()


def train_tcn(Xt, yt, Xv, yv, cfg: dict, seed: int, device):
    """Use cfg['patience'] for early stopping, or None for a fixed epoch count."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes = cfg.get('classes', getattr(models, 'CLASSES', None))
    if classes is None:
        raise ValueError("Provide cfg['classes'] in label order or define model.CLASSES")
    n_cls = len(classes)
    epochs, bs = cfg['epochs'], cfg['batch_size']
    patience = cfg.get('patience')
    if min(epochs, bs) < 1 or (patience is not None and patience < 1):
        raise ValueError('epochs, batch_size and any specified patience must be positive')
    if cfg.get('class_weight') not in (None, False, 'none'):
        raise ValueError('Disable class weighting when using the per-class sample cap')

    train = _dataset(Xt, yt, n_cls)
    val = _dataset(Xv, yv, n_cls)
    x, y = train.tensors
    if x.shape[1:] != val.tensors[0].shape[1:]:
        raise ValueError('Training and validation input shapes do not match')

    if x.ndim == 2 and not hasattr(models, 'build_model'):
        # Original TCN: the convolution runs along the selected features.
        model = models.TCN(n_cls, cfg['tcn_channels'], cfg['tcn_kernel'], cfg['tcn_dropout'])
    elif x.ndim == 3 and hasattr(models, 'build_model'):
        model = models.build_model(cfg['dataset'], x.shape[1], n_cls)
    else:
        raise ValueError('Use [N, features] with the original TCN or [N, features, records] with build_model')

    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    loss_fn = nn.CrossEntropyLoss()
    groups = [np.flatnonzero(y.numpy() == i) for i in range(n_cls)]
    val_loader = DataLoader(val, batch_size=bs, shuffle=False)
    best_f1, best_epoch = -1.0, 0
    history = []

    for epoch in range(1, epochs + 1):
        rows = _sample_epoch(groups, rng)
        loader = DataLoader(train, batch_size=bs, sampler=rows)
        model.train()
        total, correct = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()

        val_loss, pred = _validate(model, val_loader, loss_fn, device)
        truth = val.tensors[1].numpy()
        val_f1 = f1_score(truth, pred, average='macro', zero_division=0)
        if not np.isfinite([total, val_loss]).all():
            raise FloatingPointError(f'Non-finite loss at epoch {epoch}')
        history.append(dict(epoch=epoch, train_loss=total / len(rows),
                            train_accuracy=correct / len(rows), val_loss=val_loss,
                            val_accuracy=float(np.mean(pred == truth)), val_macro_f1=val_f1))
        print(f'epoch {epoch}/{epochs}  val macro-F1={val_f1:.2%}')

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif patience is not None and epoch - best_epoch >= patience:
            break

    if cfg.get('history_dir'):
        path = Path(cfg['history_dir']) / f'seed{seed}' / 'history.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    model.load_state_dict(best_state)
    model.eval()
    return model
