import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from config import load_config
from stda.models import PositionalEmbedding, SpatiotemporalTwoStreamModule
from stda.models.block import STDABlock


class STDA(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.spatiotemporal_two_stream = SpatiotemporalTwoStreamModule(
            cfg['num_channels'], cfg['emb_size'], cfg['num_samples'], target_len=cfg['target_len']
        )
        self.positions = PositionalEmbedding(cfg['target_len'] * 2, cfg['emb_size'])
        self.layers = nn.ModuleList([
            STDABlock(
                d_model=cfg['emb_size'],
                nhead=cfg['n_heads'],
                dim_feedforward=cfg['emb_size'] * 4,
                fixed_size=cfg['fixed_pool_size'],
                dropout=cfg['dropout'],
            )
            for _ in range(cfg['depth'])
        ])
        self.fc = nn.Sequential(
            nn.Linear(cfg['emb_size'], 256), nn.ELU(), nn.Dropout(0.5),
            nn.Linear(256, 32), nn.ELU(), nn.Dropout(0.5),
            nn.Linear(32, cfg['num_classes']),
        )

    def forward(self, x):
        x = self.spatiotemporal_two_stream(x)
        x = self.positions(x)
        for layer in self.layers:
            x = layer(x)
        return self.fc(x.mean(dim=1))


def _anonymous_subjects(keys):
    prefixes = [str(k).split('_')[0] if '_' in str(k) else str(k) for k in keys]
    names = {p: f's{i}' for i, p in enumerate(sorted(set(prefixes)))}
    return np.array([names[p] for p in prefixes])


def _normalize(x):
    x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
    return x.astype(np.float32)


def _split(x, y, subjects, cfg):
    num_classes = cfg['num_classes']
    split = np.full(len(y), -1, dtype=np.int64)
    indices = {0: [], 1: [], 2: []}

    for s in sorted(set(subjects)):
        for c in range(num_classes):
            idx = np.where((subjects == s) & (y == c))[0]
            n = len(idx)
            if n == 0:
                continue
            n_test = int(np.floor(0.2 * n + 0.5))
            n_val = int(np.floor(0.1 * n + 0.5))
            if n >= 5:
                n_test = max(1, n_test)
                n_val = max(1, n_val)
            n_train = n - n_test - n_val
            if n_train < 1:
                n_train, n_val, n_test = n, 0, 0
            perm = np.random.permutation(idx)
            indices[0].append(perm[:n_train])
            indices[1].append(perm[n_train:n_train + n_val])
            indices[2].append(perm[n_train + n_val:n_train + n_val + n_test])

    for s_id in (0, 1, 2):
        split[np.concatenate(indices[s_id])] = s_id

    counts = np.bincount(y, minlength=num_classes)
    target = int(counts.min())
    chosen = {0: [], 1: [], 2: []}
    for c in range(num_classes):
        total_c = int(counts[c])
        if total_c == target:
            for s_id in (0, 1, 2):
                chosen[s_id].append(np.where((y == c) & (split == s_id))[0])
            continue
        picked = {}
        remainders = []
        for s_id in (0, 1, 2):
            pool = np.where((y == c) & (split == s_id))[0]
            exact = len(pool) * target / total_c
            n_pick = int(np.floor(exact))
            picked[s_id] = list(np.random.choice(pool, size=n_pick, replace=False))
            remainders.append((exact - n_pick, s_id))
        left = target - sum(len(v) for v in picked.values())
        for _, s_id in sorted(remainders, reverse=True):
            if left == 0:
                break
            pool = np.where((y == c) & (split == s_id))[0]
            unused = np.setdiff1d(pool, picked[s_id])
            if len(unused) > 0:
                picked[s_id].append(int(unused[0]))
                left -= 1
        for s_id in (0, 1, 2):
            chosen[s_id].append(np.asarray(picked[s_id], dtype=np.int64))

    shape = (-1, 1, cfg['num_channels'], cfg['num_samples'])
    out = {}
    for s_id in (0, 1, 2):
        idx = np.concatenate(chosen[s_id])
        out[s_id] = (
            torch.tensor(x[idx].reshape(shape), dtype=torch.float32),
            torch.tensor(y[idx], dtype=torch.long),
        )
    return out


def _load_table(path, cfg):
    label_map = {80: 0, 90: 1, 100: 2, 150: 3, 200: 4}
    cols = list(range(128, 128 + cfg['num_samples'])) + [768, 769]
    if path.suffix.lower() in {'.xlsx', '.xls'}:
        df = pd.read_excel(path, header=None, usecols=cols)
    else:
        df = pd.read_csv(path, header=None, usecols=cols)
    x = df.iloc[:, :cfg['num_samples']].to_numpy(dtype=np.float64)
    raw_y = df.iloc[:, cfg['num_samples']].to_numpy()
    raw_keys = df.iloc[:, cfg['num_samples'] + 1].to_numpy()
    y = np.array([label_map.get(int(float(v)), -1) for v in raw_y], dtype=np.int64)
    keep = y >= 0
    x, y, raw_keys = x[keep], y[keep], raw_keys[keep]
    c = cfg['num_channels']
    n_trials = len(x) // c
    x = x[:n_trials * c].reshape(n_trials, -1)
    y = y[::c][:n_trials]
    keys = list(raw_keys[::c][:n_trials])
    return x, y, keys


def load_data(path, cfg):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.npz':
        with np.load(path, allow_pickle=True) as z:
            keys = set(z.files)
            if {'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test'} <= keys:
                shape = (-1, 1, cfg['num_channels'], cfg['num_samples'])
                return {
                    s_id: (
                        torch.tensor(z[f'X_{name}'].reshape(shape), dtype=torch.float32),
                        torch.tensor(z[f'y_{name}'], dtype=torch.long),
                    )
                    for s_id, name in enumerate(('train', 'val', 'test'))
                }
            x = np.asarray(z['X_trials'], dtype=np.float64)
            y = np.asarray(z['Y_trials'], dtype=np.int64)
            raw_keys = z['trial_names'] if 'trial_names' in keys else None
        subjects = _anonymous_subjects(raw_keys) if raw_keys is not None else np.full(len(y), 'all', dtype=object)
    elif suffix in {'.xlsx', '.xls', '.csv'}:
        x, y, raw_keys = _load_table(path, cfg)
        subjects = _anonymous_subjects(raw_keys)
    else:
        raise ValueError(f'Unsupported data suffix: {suffix}')

    x = _normalize(x)
    return _split(x, y, subjects, cfg)


def train(cfg, data, device):
    train_loader = DataLoader(TensorDataset(*data[0]), batch_size=cfg['batch_size'], shuffle=True)
    val_loader = DataLoader(TensorDataset(*data[1]), batch_size=cfg['batch_size'], shuffle=False)
    test_loader = DataLoader(TensorDataset(*data[2]), batch_size=cfg['batch_size'], shuffle=False)

    model = STDA(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=125, gamma=0.5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc = -1.0
    best_state = None
    start = time.time()
    for epoch in range(cfg['epochs']):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = xb + torch.randn_like(xb) * 0.01
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb.to(device))
                correct += (out.argmax(1).cpu() == yb).sum().item()
                total += len(yb)
        val_acc = correct / total
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
        print(f"Epoch [{epoch + 1}/{cfg['epochs']}] Time: {time.time() - start:.1f}s | "
              f"Val Acc: {val_acc:.4f}", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            preds.extend(model(xb.to(device)).argmax(1).cpu().numpy())
            labels.extend(yb.numpy())
    print(f'Test Accuracy : {accuracy_score(labels, preds):.4f}', flush=True)
    print(f'Weighted F1   : {f1_score(labels, preds, average="weighted"):.4f}', flush=True)
    print(f'Kappa Score   : {cohen_kappa_score(labels, preds):.4f}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='new_event_salt.xlsx')
    p.add_argument('--config', default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = load_data(args.data, cfg)
    train(cfg, data, device)


if __name__ == '__main__':
    main()
