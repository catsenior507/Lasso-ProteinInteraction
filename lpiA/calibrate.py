"""Probability calibration + decision-threshold selection.

Problem: 29% of screening predictions exceed 0.9 even for pairs known to be
inactive (wild-type MccJ25 on integrins). Raw logits are therefore not usable as
probabilities, and a fixed 0.5 cut-off is meaningless.

Method (standard, cheap):
  1. score a held-out set with peptide-grouped folds (no leakage),
  2. fit a single temperature T minimising NLL (Guo et al. 2017),
  3. report ECE before/after and pick an operating threshold that maximises F1
     (plus the threshold that reaches >=90% precision, for screening use).

Output: JSON with T, ECE before/after, thresholds, and calibrated metrics.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import Config
from .data import PairDataset, collate_fn
from .eval import build_loaded


def ece(scores, labels, bins=15):
    """Expected calibration error."""
    edges = np.linspace(0, 1, bins + 1)
    total = len(scores)
    err = 0.0
    for bi, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        # the last bin must be closed: sigmoid can return exactly 1.0
        m = (scores >= lo) & (scores <= hi) if bi == len(edges) - 2 \
            else (scores >= lo) & (scores < hi)
        if m.sum() == 0:
            continue
        conf = scores[m].mean()
        acc = labels[m].mean()
        err += (m.sum() / total) * abs(conf - acc)
    return float(err)


@torch.no_grad()
def collect_scores(model, loader, device):
    model.eval()
    logits, labels = [], []
    for batch in loader:
        out = model(batch['seq1_ids'].to(device), batch['seq1_mask'].to(device),
                    batch['seq2_ids'].to(device), batch['seq2_mask'].to(device))
        logits.append(out[0].detach().cpu())
        labels.append(batch['label'])
    return torch.cat(logits), torch.cat(labels)


def training_folds(cfg, df):
    """Rebuild the exact fold assignment of train.run_cv (same splitter, same seed)."""
    k = cfg.eval.cv_folds
    idx = np.arange(len(df))
    if cfg.eval.cv_mode == 'grouped' and cfg.data.group_col in df.columns:
        split = GroupKFold(n_splits=k).split(idx, groups=df[cfg.data.group_col].values)
    elif cfg.train.label_type == 'energy':
        split = KFold(n_splits=k, shuffle=True, random_state=cfg.train.seed).split(idx)
    else:
        split = StratifiedKFold(n_splits=k, shuffle=True,
                                random_state=cfg.train.seed).split(
            np.zeros(len(df)), df['label'].values)
    return list(split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt_dir', required=True)
    ap.add_argument('--out', default='calibration.json')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    cfg._base_dir = os.path.dirname(os.path.abspath(args.config))
    tok = AutoTokenizer.from_pretrained(cfg.model.esm_model)
    df = pd.read_csv(cfg.data.pairs_csv)
    print(f'pairs: {len(df)} | labels {df.label.value_counts().to_dict()}')

    # folds are rebuilt exactly like train.run_cv; checkpoints are matched BY FOLD
    # NUMBER (fold{i}_best.pt), never by sorted filename index (which could pick
    # fold0_latest.pt or shift everything when a file is missing).
    folds = training_folds(cfg, df)

    all_logits, all_labels = [], []
    for fi, (_tr_idx, te_idx) in enumerate(folds):
        ckpt_path = os.path.join(args.ckpt_dir, f'fold{fi}_best.pt')
        if not os.path.exists(ckpt_path):
            print(f'  fold {fi}: no {ckpt_path} - skipped')
            continue
        te = df.iloc[te_idx]
        if len(te) == 0 or te.label.nunique() < 2:
            continue
        model = build_loaded(cfg, ckpt_path, args.device)
        loader = DataLoader(PairDataset(te, tok, cfg.data.max_len, 'binary',
                                        energy_col='energy'),
                            batch_size=24, collate_fn=collate_fn)
        lg, lb = collect_scores(model, loader, args.device)
        print(f'  fold {fi}: n={len(lb)} pos={int(lb.sum())} '
              f'({os.path.basename(ckpt_path)})')
        all_logits.append(lg); all_labels.append(lb)
        del model
        torch.cuda.empty_cache()

    logits = torch.cat(all_logits).float()
    labels = torch.cat(all_labels).float().numpy()
    print(f'collected {len(labels)} held-out predictions, positives {int(labels.sum())}')

    # --- temperature scaling on the logit
    T = nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=200)
    bce = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = bce(logits / T.clamp(min=1e-3), torch.from_numpy(labels).float())
        loss.backward()
        return loss
    opt.step(closure)

    raw_p = torch.sigmoid(logits).numpy()
    cal_p = torch.sigmoid(logits / T.clamp(min=1e-3)).detach().numpy()
    results = {
        'n': int(len(labels)), 'positives': int(labels.sum()),
        'temperature': float(T.item()),
        'auc_raw': float(roc_auc_score(labels, raw_p)),
        'auc_calibrated': float(roc_auc_score(labels, cal_p)),
        'ece_raw': ece(raw_p, labels),
        'ece_calibrated': ece(cal_p, labels),
        'mean_prob_raw': float(raw_p.mean()), 'mean_prob_calibrated': float(cal_p.mean()),
        'base_rate': float(labels.mean()),
    }
    # thresholds on calibrated probabilities
    prec, rec, thr = precision_recall_curve(labels, cal_p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    best = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    results['threshold_max_f1'] = float(thr[best]) if len(thr) else 0.5
    results['f1_at_max'] = float(f1[best]) if len(f1) else float('nan')
    ok = np.where(prec[:-1] >= 0.90)[0]
    results['threshold_precision_90'] = float(thr[ok[0]]) if len(ok) else None
    results['precision_at_90_thr'] = float(prec[ok[0]]) if len(ok) else None
    results['f1_at_090'] = float(f1[ok[0]]) if len(ok) else None

    print(json.dumps(results, indent=2))
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
