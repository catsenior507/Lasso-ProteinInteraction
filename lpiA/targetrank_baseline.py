"""Baseline for P0-3: the released checkpoint, evaluated on the SAME by-target folds.

Without this, comparing the paired-loss run to A+C's 0.6430 would confound two changes
(loss AND dataset). Here only the loss differs.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from .config import Config
from .model import InteractionPredictor


def group_folds(df, col, k, seed):
    rng = np.random.RandomState(seed)
    groups = np.array(sorted(df[col].unique()))
    rng.shuffle(groups)
    return np.array_split(groups, k)


def auc_of(y, s):
    """Mann-Whitney AUC with tie handling (0.5 for a fully tied input)."""
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y > 0.5], s[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    from scipy.stats import rankdata
    ranks = rankdata(np.concatenate([pos, neg]))     # average ranks for ties
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def score(model, rows, tok, device, max_len, pep_len=128, bs=8):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            c = rows[i:i + bs]
            t1 = tok(list(c.prot_seq), return_tensors='pt', max_length=max_len,
                     truncation=True, padding='max_length').to(device)
            t2 = tok(list(c.pep_seq), return_tensors='pt', max_length=pep_len,
                     truncation=True, padding='max_length').to(device)
            lg, _, _ = model(t1['input_ids'], t1['attention_mask'],
                             t2['input_ids'], t2['attention_mask'])
            out.append(lg.detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(out) if out else np.zeros(0)


def main():
    cfg = Config.from_yaml('config_targetrank.yaml')
    cfg._base_dir = os.getcwd()
    device = 'cuda'
    df = pd.read_csv(cfg.data.pairs_csv)
    tok = AutoTokenizer.from_pretrained(cfg.model.esm_model)
    model = InteractionPredictor(
        esm_model_name=cfg.model.esm_model, lassoesm_model_name=cfg.model.lassoesm_model,
        h_dim=cfg.model.h_dim, n_heads=cfg.model.n_heads, k=cfg.model.k,
        dropout=cfg.model.dropout, ban_dropout=cfg.model.ban_dropout,
        freeze_esm=False, lassoesm_unfreeze=cfg.model.get('lassoesm_unfreeze', 0),
        dual_head=False, use_topo=False).to(device)
    ck = torch.load('../PRP49/runs_improved_grouped/checkpoints/fold0_best.pt',
                    map_location=device)
    sd = ck.get('state_dict', ck)
    full = model.state_dict()
    full.update({k: v for k, v in sd.items() if k in full})
    model.load_state_dict(full)
    print('loaded released checkpoint')

    folds = group_folds(df, 'prot_id', cfg.eval.cv_folds, cfg.train.seed)
    aucs = []
    for fi, te_groups in enumerate(folds):
        te = df[df.prot_id.isin(te_groups)]
        if len(te) < 10:
            continue
        sc = score(model, te, tok, device, cfg.data.max_len)
        a = auc_of(te.label.values, sc)
        aucs.append(a)
        print(f'  fold {fi}: test pairs {len(te)} AUC {a:.4f}')
    res = {'protocol': 'by-target grouped CV, released checkpoint, no retraining',
           'aucs': aucs, 'auc_mean': float(np.mean(aucs)), 'auc_std': float(np.std(aucs))}
    print(json.dumps(res, indent=2))
    json.dump(res, open('../results/targetrank_baseline.json', 'w'), indent=2)
    print('BASELINE_DONE')


if __name__ == '__main__':
    main()
