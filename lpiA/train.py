"""Training loop with CV support, early stopping, alignment loss hook."""
import os
import json
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.model_selection import (StratifiedKFold, GroupKFold,
                                     GroupShuffleSplit, StratifiedShuffleSplit)

from .config import Config
from .ckpt import maybe_resume, save_best, save_resume, load_state, ckpt_paths
from .data import PairDataset, collate_fn, load_pairs, load_alignment_labels, load_topo_annotations
from .model import InteractionPredictor
from .losses import binary_loss, alignment_loss, ranking_loss


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg):
    return InteractionPredictor(
        esm_model_name=cfg.model.esm_model,
        lassoesm_model_name=cfg.model.lassoesm_model,
        h_dim=cfg.model.h_dim, n_heads=cfg.model.n_heads, k=cfg.model.k,
        dropout=cfg.model.dropout, ban_dropout=cfg.model.ban_dropout,
        freeze_esm=cfg.model.freeze_esm,
        lassoesm_unfreeze=cfg.model.lassoesm_unfreeze,
        dual_head=cfg.model.dual_head,
        use_topo=bool(cfg.model.get('use_topo')),
        affinity_bound=(tuple(cfg.model.get('affinity_bound'))
                        if cfg.model.get('affinity_bound') else None),
        base_head=bool(cfg.model.get('base_head')))


def train_one(model, loader, optimizer, pos_weight, cfg, device):
    model.train()
    total = 0.0
    align_total = 0.0
    n = 0
    n_align = 0
    for i, batch in enumerate(loader):
        ids1 = batch['seq1_ids'].to(device)
        m1 = batch['seq1_mask'].to(device)
        ids2 = batch['seq2_ids'].to(device)
        m2 = batch['seq2_mask'].to(device)
        lab = batch['label'].to(device)
        topo = batch['topo'].to(device) if batch.get('topo') is not None else None
        logits, att, aff = model(ids1, m1, ids2, m2, seq2_topo=topo)
        if cfg.train.label_type == 'energy':
            # regression mode: the label is a continuous affinity, so BCE is
            # meaningless (it goes negative for labels > 1). Use a robust
            # regression loss on the affinity head (or the main head if single).
            pred = aff if (cfg.model.dual_head and aff is not None) else logits
            loss = nn.functional.huber_loss(pred, lab, delta=1.0)
            rank_w = cfg.train.get('rank_loss_weight')
            if rank_w:
                rl = ranking_loss(pred, (lab > lab.median()).float())
                if rl is not None:
                    loss = loss + rank_w * rl
        else:
            loss = binary_loss(logits, lab, pos_weight=pos_weight)
            rank_w = cfg.train.get('rank_loss_weight')
            if rank_w:
                rl = ranking_loss(logits, lab)
                if rl is not None:
                    loss = loss + rank_w * rl
            if cfg.model.dual_head and aff is not None:
                loss = loss + nn.functional.mse_loss(aff, lab)
        if cfg.train.align_loss_weight:
            al = alignment_loss(att, batch.get('align'))
            if al is not None:
                loss = loss + cfg.train.align_loss_weight * al
                align_total += al.item()
                n_align += 1
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += loss.item() * len(lab)
        n += len(lab)
    return total / max(n, 1), n_align


@torch.no_grad()
def predict(model, loader, device, use_affinity=False):
    """Score a loader.

    In energy+dual_head mode train_one() regresses on the affinity head, so the
    same head must be used for validation, model selection and reporting.
    """
    model.eval()
    out_list, keys_list = [], []
    for batch in loader:
        ids1 = batch['seq1_ids'].to(device)
        m1 = batch['seq1_mask'].to(device)
        ids2 = batch['seq2_ids'].to(device)
        m2 = batch['seq2_mask'].to(device)
        topo = batch['topo'].to(device) if batch.get('topo') is not None else None
        logits, _, aff = model(ids1, m1, ids2, m2, seq2_topo=topo)
        out = aff if (use_affinity and aff is not None) else logits
        out_list.append(out.cpu().numpy())
        keys_list.extend(batch['keys'])
    return np.concatenate(out_list), keys_list


def evaluate_scores(scores, labels, label_type='binary'):
    """Binary: (AUC, AP). Regression: (Spearman rho, -RMSE) - both "higher is better"."""
    if label_type == 'energy':
        from scipy.stats import spearmanr
        from sklearn.metrics import mean_squared_error
        rho = spearmanr(labels, scores).correlation
        if np.isnan(rho):
            rho = 0.0
        rmse = mean_squared_error(labels, scores) ** 0.5
        return float(rho), float(-rmse)
    from sklearn.metrics import roc_auc_score, average_precision_score
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = float('nan')
    ap = average_precision_score(labels, scores)
    return auc, ap


def load_warmup_weights(model, ckpt_path, device):
    """Transfer shape-matching tensors (BAN + heads) from a warmup checkpoint.

    Warmup used dual ESM-2 35M; L2 uses 35M + LassoESM 650M, so encoder
    weights differ in shape and are skipped - only the fusion/head weights
    (the curriculum-learning payload) are transferred.
    """
    sd = torch.load(ckpt_path, map_location=device)
    own = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    own.update(keep)
    model.load_state_dict(own)
    print(f'init from {ckpt_path}: {len(keep)}/{len(own)} tensors transferred '
          f'(e.g. {sorted(keep)[:3]})', flush=True)
    return model


def _uses_affinity(cfg):
    """True when label_type=energy and the model was trained with dual_head."""
    return bool(cfg.train.label_type == 'energy' and cfg.model.get('dual_head'))


def _make_inner_split(cfg, df, tr, all_labels, frac, seed):
    """Split a training fold into fit / early-stop validation indices.

    Mirrors the outer CV scheme: grouped when cv_mode=grouped, stratified
    otherwise (falls back to a random split for continuous energy labels).
    Rows with propagated (inferred) labels go to the fit side: their label is not
    an experimental observation and must not select an epoch.
    """
    groups = df[cfg.data.group_col].values if cfg.data.group_col in df.columns else None
    if cfg.eval.cv_mode == 'grouped' and groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
        fit_pos, val_pos = next(splitter.split(tr, groups=groups[tr]))
    else:
        try:
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
            fit_pos, val_pos = next(splitter.split(tr, all_labels[tr]))
        except ValueError:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(tr))
            n_val = max(1, int(round(frac * len(tr))))
            val_pos, fit_pos = perm[:n_val], perm[n_val:]
    fit_idx, val_idx = tr[fit_pos], tr[val_pos]
    if 'propagated' in df.columns:
        pm = df['propagated'].fillna(False).astype(bool).values
        if pm[val_idx].any():
            fit_idx = np.concatenate([fit_idx, val_idx[pm[val_idx]]])
            val_idx = val_idx[~pm[val_idx]]
    return fit_idx, val_idx


def run_cv(cfg, device, fold_filter=-1):
    """Cross-validated training per config; returns summary dict.

    fold_filter >= 0 runs a single fold, which is how the parallel array splits the
    work. It is passed in rather than read from `args`: the first version referenced
    the module-level argparse result inside this function, which does not exist here,
    and every array task died with NameError within a minute.
    """
    df = load_pairs(cfg.data.pairs_csv)
    tok = AutoTokenizer.from_pretrained(cfg.model.esm_model)
    folds = cfg.eval.cv_folds
    all_scores = np.zeros(len(df))
    scored = np.zeros(len(df), dtype=bool)
    if cfg.train.label_type == 'energy':
        ecol = cfg.data.get('energy_col') or 'energy'
        if ecol not in df.columns:
            raise KeyError(f"label_type=energy but no '{ecol}' column in {cfg.data.pairs_csv}")
        all_labels = df[ecol].values.astype(float)
        pos_weight = 1.0
    else:
        all_labels = df['label'].values.astype(float)
        pos = (all_labels == 1).sum()
        pos_weight = max((len(df) - pos) / max(pos, 1), 1.0)

    # alignment labels (L_align): only when weight > 0
    align_map = {}
    if cfg.train.align_loss_weight:
        align_map = load_alignment_labels(cfg.data.align_labels_json)
        _probe = PairDataset(df, tok, cfg.data.max_len, cfg.train.label_type, align_map=align_map,
                             energy_col=cfg.data.get('energy_col') or 'energy')
        n_hit = sum(1 for _, row in df.iterrows() if _probe._match_align(row) is not None)
        print(f'L_align: {len(align_map)} structural matrices, {n_hit}/{len(df)} pairs matched')

    # II2: topology annotations for the peptide side
    topo_map = {}
    if cfg.model.get('use_topo'):
        topo_map = load_topo_annotations(cfg.data.get('topo_csv'))
        n_topo = sum(1 for _, row in df.iterrows() if row['pep_seq'] in topo_map)
        print(f'topo channel: {len(topo_map)} annotated peptides in DB, '
              f'{n_topo}/{len(df)} pairs annotated')

    if cfg.eval.cv_mode == 'grouped' and cfg.data.group_col in df.columns:
        splitter = GroupKFold(n_splits=folds).split(np.arange(len(df)), groups=df[cfg.data.group_col].values)
    elif cfg.train.label_type == 'energy':
        from sklearn.model_selection import KFold
        splitter = KFold(n_splits=folds, shuffle=True,
                         random_state=cfg.train.seed).split(np.arange(len(df)))
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg.train.seed).split(
            np.zeros(len(df)), all_labels)

    fold_metrics = []
    for fold, (tr, te) in enumerate(splitter):
        if fold_filter >= 0 and fold != fold_filter:
            continue          # single-fold mode: lets --array run the folds in parallel
        set_seed(cfg.train.seed)
        model = build_model(cfg).to(device)
        if cfg.train.get('init_ckpt'):
            ckpt = cfg.train.init_ckpt
            if '{fold}' in ckpt:
                cand = ckpt.replace('{fold}', str(fold))
            else:
                cand = ckpt
            if os.path.exists(cand):
                model = load_warmup_weights(model, cand, device)
            else:
                print(f'WARN init_ckpt not found: {cand}', flush=True)
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        # Evaluation must never see propagated (inferred) labels: their supervision
        # came from family propagation, so scoring on them measures the propagation
        # rule, not the model. They stay in the TRAINING split only.
        eval_te = te
        if 'propagated' in df.columns:
            prop_mask = df.iloc[te]['propagated'].fillna(False).astype(bool).values
            if prop_mask.any() and (~prop_mask).sum() >= 10:
                eval_te = te[~prop_mask]
                if fold == 0:
                    print(f'  [eval] excluding {int(prop_mask.sum())} propagated rows '
                          f'from the test fold; {len(eval_te)} original rows kept')
        te_loader = DataLoader(PairDataset(df.iloc[eval_te], tok, cfg.data.max_len, cfg.train.label_type,
                                           topo_map=topo_map,
                                           energy_col=cfg.data.get('energy_col') or 'energy'),
                               batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate_fn)
        # ---- separate model selection from the test fold ----
        # The test fold must not choose the epoch. Carve an inner validation set
        # out of the training fold, with the same grouping rule as the outer CV.
        inner_frac = float(cfg.train.get('inner_val_frac', 0.1) or 0.0)
        use_test_early = inner_frac <= 0 or len(tr) < 20
        if not use_test_early:
            fit_idx, val_idx = _make_inner_split(cfg, df, tr, all_labels, inner_frac,
                                                 cfg.train.seed + fold)
            val_ok = len(val_idx) > 0 and (cfg.train.label_type != 'binary'
                                           or len(np.unique(all_labels[val_idx])) == 2)
            if not val_ok:
                print(f'  [WARN] fold {fold}: inner validation split degenerate; '
                      f'early stopping falls back to the test fold (biased)', flush=True)
                use_test_early = True
        if use_test_early:
            fit_idx, val_idx = tr, eval_te
            val_labels = all_labels[eval_te]
        else:
            val_labels = all_labels[val_idx]
        fit_loader = DataLoader(
            PairDataset(df.iloc[fit_idx], tok, cfg.data.max_len, cfg.train.label_type,
                        align_map=align_map, topo_map=topo_map,
                        energy_col=cfg.data.get('energy_col') or 'energy'),
            batch_size=cfg.train.batch_size, shuffle=True, collate_fn=collate_fn,
            drop_last=len(fit_idx) > cfg.train.batch_size)   # BAN's BatchNorm1d needs batch>1
        val_loader = te_loader if use_test_early else DataLoader(
            PairDataset(df.iloc[val_idx], tok, cfg.data.max_len, cfg.train.label_type,
                        topo_map=topo_map,
                        energy_col=cfg.data.get('energy_col') or 'energy'),
            batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate_fn)
        if not use_test_early:
            print(f'  [cv] fold {fold}: early stopping on {len(val_idx)} inner-validation '
                  f'rows; test fold ({len(eval_te)} rows) kept out of selection', flush=True)
        best_auc, bad, best_state = -1.0, 0, None
        ckpt_dir = cfg.paths.checkpoint_dir
        os.makedirs(ckpt_dir, exist_ok=True)
        # Resume support: a wall-clock kill used to discard every completed epoch
        # because state lived only in memory. Now every `ckpt_every` epochs the
        # rolling checkpoint is overwritten atomically, and training restarts from it.
        start_ep, resumed_best = maybe_resume(ckpt_dir, fold, model, optimizer, device)
        if resumed_best > best_auc:
            best_auc = resumed_best
            # A resumed run must restore the HISTORICAL BEST weights: if no epoch
            # beats the old best, the final report would otherwise use the current
            # (last) weights while claiming the resumed best score.
            _, best_path = ckpt_paths(ckpt_dir, fold)
            if os.path.exists(best_path):
                best_state, _ = load_state(best_path, map_location='cpu')
        ckpt_every = int(cfg.train.get('ckpt_every') or 10)
        use_affinity = _uses_affinity(cfg)
        for ep in range(start_ep, cfg.train.epochs):
            loss, n_align = train_one(model, fit_loader, optimizer, pos_weight, cfg, device)
            sc, _ = predict(model, val_loader, device, use_affinity=use_affinity)
            auc, ap = evaluate_scores(sc, val_labels, cfg.train.label_type)
            if auc > best_auc:
                best_auc, bad = auc, 0
                best_state = copy.deepcopy(model.state_dict())
                save_best(ckpt_dir, fold, best_state,
                          {'auc': float(auc), 'ap': float(ap), 'ep': ep,
                           'validation': 'test_fold' if use_test_early else 'inner_val'})
            else:
                bad += 1
                if bad >= cfg.train.patience:
                    break
            if (ep + 1) % ckpt_every == 0:
                save_resume(ckpt_dir, fold, model, optimizer, ep, best_auc)
                print(f'  [ckpt] fold {fold} ep {ep}: rolling checkpoint saved', flush=True)
            if ep % 10 == 0:
                m1, m2 = ('Spearman', 'RMSE') if cfg.train.label_type == 'energy' else ('AUC', 'AP')
                v2 = -ap if cfg.train.label_type == 'energy' else ap
                print(f'  fold {fold} ep {ep}: loss {loss:.4f} val {m1} {auc:.3f} '
                      f'{m2} {v2:.3f} (align batches {n_align})', flush=True)
        save_resume(ckpt_dir, fold, model, optimizer, cfg.train.epochs - 1, best_auc)
        model.load_state_dict(best_state if best_state is not None else model.state_dict())
        sc, _ = predict(model, te_loader, device, use_affinity=use_affinity)
        auc, ap = evaluate_scores(sc, all_labels[eval_te], cfg.train.label_type)
        fold_metrics.append(dict(fold=fold, auc=float(auc), ap=float(ap),
                                 n_test=int(len(eval_te)),
                                 early_stop=('test_fold(legacy)' if use_test_early
                                             else 'inner_val')))
        # sc has len(eval_te) when propagated rows were excluded - must scatter with
        # the SAME index, otherwise numpy raises a shape mismatch (this crashed the
        # first propagation run at the end of fold 0).
        all_scores[eval_te] = sc
        scored[eval_te] = True
        m1, m2 = ('Spearman', 'RMSE') if cfg.train.label_type == 'energy' else ('AUC', 'AP')
        v2 = -ap if cfg.train.label_type == 'energy' else ap
        print(f'fold {fold}: {m1} {auc:.3f} {m2} {v2:.3f}', flush=True)

    # Propagated rows are excluded from evaluation, so they never receive a score
    # and would sit at their initial 0.0 - the overall metric must use the same
    # subset, otherwise it is computed partly on placeholder values.
    if 'propagated' in df.columns:
        eval_mask = ~df['propagated'].fillna(False).astype(bool).values
    else:
        eval_mask = np.ones(len(df), dtype=bool)
    # Only rows that actually received a prediction: --fold N leaves the other
    # folds at their zero initialisation, which must not enter the overall metric.
    eval_mask = eval_mask & scored
    overall_auc, overall_ap = evaluate_scores(all_scores[eval_mask], all_labels[eval_mask],
                                              cfg.train.label_type)
    summary = dict(
        folds=fold_metrics,
        auc_mean=float(np.mean([m['auc'] for m in fold_metrics])),
        auc_std=float(np.std([m['auc'] for m in fold_metrics])),
        ap_mean=float(np.mean([m['ap'] for m in fold_metrics])),
        overall_auc=float(overall_auc), overall_ap=float(overall_ap),
        n_evaluated=int(eval_mask.sum()),
        single_fold=bool(fold_filter >= 0),
        overall_scope=('fold %d only' % fold_filter if fold_filter >= 0 else 'all folds'))
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    with open(os.path.join(cfg.paths.output_dir, 'cv_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--init_ckpt', default=None,
                        help='warmup checkpoint to initialise BAN/heads (curriculum S1->S2); '
                             'may contain {fold}')
    parser.add_argument('--out_suffix', default=None, help='override output_dir/checkpoint_dir suffix')
    parser.add_argument('--fold', type=int, default=-1,
                        help='run a single CV fold (0-based); -1 runs all folds. '
                             'The 5-fold serial run needs ~65 h at ~8 min/epoch, far beyond '
                             'the 24 h limit, so folds must run as parallel array tasks.')
    args = parser.parse_args()
    cfg = Config.from_yaml(args.config)
    cfg._base_dir = os.path.dirname(os.path.abspath(args.config))
    if args.init_ckpt:
        cfg._d.setdefault('train', {})['init_ckpt'] = args.init_ckpt
    if args.out_suffix:
        cfg._d['paths']['output_dir'] = f'./runs_{args.out_suffix}'
        cfg._d['paths']['checkpoint_dir'] = f'./runs_{args.out_suffix}/checkpoints'
    if args.fold >= 0 and not args.out_suffix:
        # guard against parallel folds silently sharing one checkpoint directory,
        # which makes a job resume another job's finished weights and "train" nothing
        cfg._d['paths']['output_dir'] = f'./runs_fold{args.fold}'
        cfg._d['paths']['checkpoint_dir'] = f'./runs_fold{args.fold}/checkpoints'
    device = (torch.device('cuda' if torch.cuda.is_available() else 'cpu')
              if args.device == 'auto' else torch.device(args.device))
    print(f'device: {device}')
    run_cv(cfg, device, args.fold)


if __name__ == '__main__':
    main()
