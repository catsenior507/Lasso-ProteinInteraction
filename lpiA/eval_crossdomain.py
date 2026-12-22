"""Cross-domain generalisation test: does the lasso-trained binder classifier
rank ordinary (non-lasso) peptide-protein complexes correctly?

Uses the Propedia-derived test set with three difficulty levels of negatives
(shuffled peptide / another real peptide on the same receptor). Reports AUC for
each comparison plus per-receptor AUC medians, which shows whether performance
is carried by a few easy receptors.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

from .config import Config
from .model import InteractionPredictor


@torch.no_grad()
def score_all(model, tok, device, df, max_len, pep_max_len, batch=24):
    model.eval()
    out = []
    for s in range(0, len(df), batch):
        chunk = df.iloc[s:s + batch]
        t = tok(list(chunk.prot_seq), truncation=True, max_length=max_len,
                padding='max_length', return_tensors='pt')
        p = tok(list(chunk.pep_seq), truncation=True, max_length=pep_max_len,
                padding='max_length', return_tensors='pt')
        logits, _, _ = model(t['input_ids'].to(device), t['attention_mask'].to(device),
                             p['input_ids'].to(device), p['attention_mask'].to(device))
        out.extend(logits.detach().cpu().numpy().tolist())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt_dir', required=True, help='dir with fold*_best.pt (ensemble over folds)')
    ap.add_argument('--test_csv', required=True)
    ap.add_argument('--out', default='crossdomain_results.json')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    cfg._base_dir = os.path.dirname(os.path.abspath(args.config))
    tok = AutoTokenizer.from_pretrained(cfg.model.esm_model)
    df = pd.read_csv(args.test_csv)
    print(f'test pairs: {len(df)} | {df.neg_type.value_counts().to_dict()}')

    ckpts = sorted(f for f in os.listdir(args.ckpt_dir) if f.endswith('.pt') and f.startswith('fold'))
    print(f'ensemble over {len(ckpts)} checkpoints: {ckpts}')
    scores = np.zeros(len(df))
    for ck in ckpts:
        model = InteractionPredictor(
            esm_model_name=cfg.model.esm_model, lassoesm_model_name=cfg.model.lassoesm_model,
            h_dim=cfg.model.h_dim, n_heads=cfg.model.n_heads, k=cfg.model.k,
            dropout=cfg.model.dropout, ban_dropout=cfg.model.ban_dropout,
            freeze_esm=False, lassoesm_unfreeze=0, dual_head=False, use_topo=False).to(args.device)
        sd = torch.load(os.path.join(args.ckpt_dir, ck), map_location=args.device)
        model.load_state_dict(sd.get('state_dict', sd), strict=False)
        s = score_all(model, tok, args.device, df, cfg.data.max_len, cfg.data.get('pep_max_len', 128))
        scores += s
        print(f'  {ck}: mean logit {s.mean():+.3f}')
        del model
        torch.cuda.empty_cache()
    df['score'] = scores / len(ckpts)

    results = {'n_pairs': len(df), 'n_checkpoints': len(ckpts), 'receptors': int(df.prot_id.nunique())}
    pos = df[df.label == 1]
    for neg_type in ('easy_shuffled', 'hard_real'):
        neg = df[df.neg_type == neg_type]
        if len(neg) == 0:
            continue
        sub = pd.concat([pos, neg])
        auc = roc_auc_score(sub.label, sub.score)
        results[f'auc_vs_{neg_type}'] = float(auc)
        results[f'n_{neg_type}'] = int(len(neg))
        print(f'AUC (positive vs {neg_type}): {auc:.4f}  (n_pos={len(pos)}, n_neg={len(neg)})')

        # per-receptor AUC: is the signal broad or driven by a few receptors?
        per = []
        for pid, grp in sub.groupby('prot_id'):
            if grp.label.nunique() < 2 or len(grp) < 4:
                continue
            per.append(roc_auc_score(grp.label, grp.score))
        if per:
            results[f'per_receptor_auc_median_{neg_type}'] = float(np.median(per))
            results[f'per_receptor_auc_mean_{neg_type}'] = float(np.mean(per))
            results[f'n_receptors_{neg_type}'] = len(per)
            print(f'  per-receptor AUC: median {np.median(per):.3f} mean {np.mean(per):.3f} (n={len(per)})')

    # score separation diagnostics
    results['pos_median_score'] = float(pos.score.median())
    results['easy_median_score'] = float(df[df.neg_type == 'easy_shuffled'].score.median())
    hard = df[df.neg_type == 'hard_real']
    if len(hard):
        results['hard_median_score'] = float(hard.score.median())
    print(json.dumps(results, indent=2))
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    df.sort_values('score', ascending=False).to_csv(args.out.replace('.json', '_scored.csv'),
                                                    index=False, lineterminator='\n')


if __name__ == '__main__':
    main()
