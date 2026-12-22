"""Evaluation: held-out metrics, ring-dependence ablation, baselines."""
import json
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import Config
from .data import PairDataset, collate_fn, load_pairs, load_topo_map_if_enabled
from .model import InteractionPredictor
from .train import predict, evaluate_scores, set_seed
from .ckpt import load_model_state


def load_ckpt(model, ckpt_path, device):
    """Load a checkpoint written by ckpt.save_best/save_resume (or a bare state dict)."""
    load_model_state(model, ckpt_path, device=device)
    return model


def ring_ablation(cfg, model, tok, device, df_base, ablation_csv):
    """Compare scores of (lasso, ring-open, distal-control) triples.

    Requires ablation_set.csv with columns orig/seq/kind; and a base pairs
    dataframe containing the original peptide x target protein sequence.
    """
    abl = pd.read_csv(ablation_csv)
    topo_map = load_topo_map_if_enabled(cfg)
    rows = []
    for orig, grp in abl.groupby('orig'):
        base = df_base[df_base['pep_seq'] == orig]
        # map orig id -> pairs csv pep_id
        base2 = df_base[df_base['pep_id'].astype(str).str.startswith(orig)]
        base = base2 if len(base2) else base
        if not len(base):
            continue
        prot_seq = base.iloc[0]['prot_seq']
        base_pep = base.iloc[0]['pep_seq']
        scores = {}
        # score the parent lasso peptide itself (baseline for deltas)
        dfb = pd.DataFrame([{'prot_seq': prot_seq, 'pep_seq': base_pep, 'label': 1,
                             'pep_id': orig, 'pdb': 'ablation'}])
        lb = DataLoader(PairDataset(dfb, tok, cfg.data.max_len, 'binary', topo_map=topo_map),
                        batch_size=8, shuffle=False, collate_fn=collate_fn)
        scb, _ = predict(model, lb, device)
        scores['lasso'] = float(scb[0])
        for _, r in grp.iterrows():
            dfx = pd.DataFrame([{'prot_seq': prot_seq, 'pep_seq': r['seq'], 'label': 1, 'pep_id': r['pep_id'], 'pdb': 'ablation'}])
            loader = DataLoader(PairDataset(dfx, tok, cfg.data.max_len, 'binary', topo_map=topo_map),
                                batch_size=8, shuffle=False, collate_fn=collate_fn)
            sc, _ = predict(model, loader, device)
            scores[r['kind']] = float(sc[0])
        rows.append(dict(orig=orig, **scores))
    out = pd.DataFrame(rows)
    out_path = os.path.join(cfg.paths.output_dir, 'ablation_scores.csv')
    out.to_csv(out_path, index=False)
    # summary stats + paired Wilcoxon (acceptance: >=80% drop, p<0.05)
    if {'ring-open', 'distal-control'}.issubset(out.columns):
        lasso_s = out.get('lasso', np.nan)
        d_open = (out['ring-open'] - lasso_s).dropna()
        d_ctrl = (out['distal-control'] - lasso_s).dropna()
        n_drop = (d_open < 0).sum()
        ratio = n_drop / max(len(d_open), 1)
        print(f'ring-open vs lasso: {n_drop}/{len(d_open)} pairs with lower open-score '
              f'({ratio:.0%}; acceptance >=80%), mean delta {d_open.mean():.3f}')
        print(f'distal-control vs lasso: {(d_ctrl < 0).sum()}/{len(d_ctrl)} lower '
              f'(expect ~0), mean delta {d_ctrl.mean():.3f}')
        try:
            from scipy.stats import wilcoxon
            if len(d_open) >= 6:
                w, p = wilcoxon(d_open, alternative='less')
                print(f'paired Wilcoxon ring-open: W={w:.1f} p={p:.4f} -> '
                      f'{"PASS" if p < 0.05 else "FAIL"} (p<0.05)')
            if len(d_ctrl) >= 6:
                w2, p2 = wilcoxon(d_ctrl)
                print(f'paired Wilcoxon distal-control: W={w2:.1f} p={p2:.4f} '
                      f'(expect NOT significant)')
        except ImportError:
            print('scipy not installed; skipping Wilcoxon test')
    return out


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    cfg = Config.from_yaml(args.config)
    cfg._base_dir = os.path.dirname(os.path.abspath(args.config))
    device = (torch.device('cuda' if torch.cuda.is_available() else 'cpu')
              if args.device == 'auto' else torch.device(args.device))
    tok = AutoTokenizer.from_pretrained(cfg.model.esm_model)
    model = build_loaded(cfg, args.ckpt, device)
    topo_map = load_topo_map_if_enabled(cfg)
    df = load_pairs(cfg.data.pairs_csv)
    label_type = cfg.train.label_type
    if label_type == 'energy':
        ecol = cfg.data.get('energy_col') or 'energy'
        if ecol not in df.columns:
            raise KeyError(f"label_type=energy but no '{ecol}' column in {cfg.data.pairs_csv}")
        labels = df[ecol].values.astype(float)
    else:
        labels = df['label'].values.astype(float)
    loader = DataLoader(PairDataset(df, tok, cfg.data.max_len, label_type, topo_map=topo_map,
                                    energy_col=cfg.data.get('energy_col') or 'energy'),
                        batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate_fn)
    # energy + dual_head: train_one() regresses on the affinity head, so score that
    # head here as well instead of the classification logits.
    use_affinity = label_type == 'energy' and bool(cfg.model.dual_head)
    sc, keys = predict(model, loader, device, use_affinity=use_affinity)
    m1, m2 = evaluate_scores(sc, labels, label_type)
    if label_type == 'energy':
        print(f'held-out: Spearman {m1:.3f} RMSE {-m2:.3f}')
    else:
        print(f'held-out: AUC {m1:.3f} AP {m2:.3f}')
    if cfg.eval.ablation_csv:
        ring_ablation(cfg, model, tok, device, df, cfg.eval.ablation_csv)


def build_loaded(cfg, ckpt, device):
    aff_bound = cfg.model.get('affinity_bound')
    model = InteractionPredictor(
        esm_model_name=cfg.model.esm_model,
        lassoesm_model_name=cfg.model.lassoesm_model,
        h_dim=cfg.model.h_dim, n_heads=cfg.model.n_heads, k=cfg.model.k,
        dropout=cfg.model.dropout, ban_dropout=cfg.model.ban_dropout,
        freeze_esm=cfg.model.freeze_esm,
        lassoesm_unfreeze=cfg.model.lassoesm_unfreeze,
        dual_head=cfg.model.dual_head,
        use_topo=bool(cfg.model.get('use_topo')),
        affinity_bound=tuple(aff_bound) if aff_bound else None,
        base_head=bool(cfg.model.get('base_head'))).to(device)
    return load_ckpt(model, ckpt, device)


if __name__ == '__main__':
    main()
