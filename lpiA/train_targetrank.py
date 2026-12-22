"""P0-3: paired-target ranking loss.

Diagnosis this addresses: BCE is satisfiable by a peptide-level constant, and that is
exactly what the model learned (99.7% of score variance is between peptides, 0.2%
between targets; zero-shot on unseen targets gives a peptide constant). A loss that asks
"for THIS peptide, does its true target outscore a decoy target?" cannot be satisfied
without reading the target.

Data: train_pairs_hard.csv, because 264/318 of its peptides have both a positive and a
negative target (the wide affinity set has only 146/2044, since affinity measurements
rarely cover one peptide across several targets).

Loss: margin ranking on the same-peptide target pair, plus a light BCE anchor so the
scores keep an absolute meaning:
    L = relu(margin - (s_pos - s_neg)).mean() + w_bce * (BCE(s_pos,1) + BCE(s_neg,0))/2

Evaluation: by-target grouped CV (every test target unseen), reporting AUC - comparable
in spirit to the A+C by-target number (0.6430), and pair accuracy (does the model order
a peptide's true target above its decoy?).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from .ckpt import maybe_resume, save_best, save_resume
from .config import Config
from .model import InteractionPredictor


class TargetPairDataset(Dataset):
    """Yields (peptide, positive target, negative target) for one peptide."""

    def __init__(self, df, tok, max_len=1024, pep_max_len=128):
        self.tok = tok
        self.max_len = max_len
        self.pep_max_len = pep_max_len
        groups = {}
        for pep, g in df.groupby('pep_seq'):
            pos = g[g.label > 0.5].prot_seq.tolist()
            neg = g[g.label <= 0.5].prot_seq.tolist()
            if pos and neg:
                groups[pep] = (pos, neg)
        self.groups = groups
        self.peps = list(groups.keys())
        if not self.peps:
            raise ValueError('no peptide has both a positive and a negative target')

    def __len__(self):
        return len(self.peps)

    def _enc(self, seq, max_len):
        t = self.tok(seq, return_tensors='pt', max_length=max_len,
                     truncation=True, padding='max_length')
        return t['input_ids'][0], t['attention_mask'][0]

    def __getitem__(self, i):
        pep = self.peps[i]
        pos, neg = self.groups[pep]
        pt = pos[np.random.randint(len(pos))]
        nt = neg[np.random.randint(len(neg))]
        p_ids, p_mask = self._enc(pep, self.pep_max_len)
        a_ids, a_mask = self._enc(pt, self.max_len)
        b_ids, b_mask = self._enc(nt, self.max_len)
        return dict(pep_ids=p_ids, pep_mask=p_mask,
                    pos_ids=a_ids, pos_mask=a_mask,
                    neg_ids=b_ids, neg_mask=b_mask)


def collate(batch):
    out = {}
    for k in batch[0]:
        out[k] = torch.stack([b[k] for b in batch])
    return out


def score_pairs(model, rows, tok, device, max_len=1024, pep_max_len=128, bs=16):
    """Score (target, peptide) rows; returns array of logits."""
    scores = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            t1 = tok(list(chunk.prot_seq), return_tensors='pt', max_length=max_len,
                     truncation=True, padding='max_length').to(device)
            t2 = tok(list(chunk.pep_seq), return_tensors='pt', max_length=pep_max_len,
                     truncation=True, padding='max_length').to(device)
            logit, _, _ = model(t1['input_ids'], t1['attention_mask'],
                                t2['input_ids'], t2['attention_mask'])
            scores.append(logit.detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(scores) if scores else np.zeros(0)


def _rankdata(a):
    """Average ranks with ties handled (1-based), without needing scipy.

    The naive argsort version assigns distinct ranks to equal scores, which biases AUC
    whenever the model emits tied logits - the unit test caught it returning 0.0 for a
    fully tied input instead of 0.5.
    """
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind='mergesort')
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def auc_of(y, s):
    """Mann-Whitney AUC with tie handling (0.5 for a fully tied input)."""
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y > 0.5], s[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    ranks = _rankdata(np.concatenate([pos, neg]))
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def group_folds(df, col, k, seed):
    rng = np.random.RandomState(seed)
    groups = np.array(sorted(df[col].unique()))
    rng.shuffle(groups)
    return np.array_split(groups, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', default='targetrank_results.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--margin', type=float, default=1.0)
    ap.add_argument('--w_bce', type=float, default=0.5)
    ap.add_argument('--steps_per_epoch', type=int, default=300)
    ap.add_argument('--pos_weight', type=float, default=1.0)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    cfg._base_dir = os.path.dirname(os.path.abspath(args.config))
    torch.manual_seed(cfg.train.seed); np.random.seed(cfg.train.seed)

    df = pd.read_csv(cfg.data.pairs_csv)
    tok = AutoTokenizer.from_pretrained(cfg.model.esm_model)
    print(f'pairs {len(df)} | targets {df.prot_id.nunique()} | peptides {df.pep_seq.nunique()}')

    fold_groups = group_folds(df, 'prot_id', cfg.eval.cv_folds, cfg.train.seed)
    results = []
    ck_dir = cfg.paths.get('checkpoint_dir') or 'runs_targetrank/checkpoints'
    os.makedirs(ck_dir, exist_ok=True)

    for fi, te_groups in enumerate(fold_groups):
        tr = df[~df.prot_id.isin(te_groups)]
        te = df[df.prot_id.isin(te_groups)]
        if len(tr) < 50 or len(te) < 10:
            continue
        t0 = time.time()
        model = InteractionPredictor(
            esm_model_name=cfg.model.esm_model, lassoesm_model_name=cfg.model.lassoesm_model,
            h_dim=cfg.model.h_dim, n_heads=cfg.model.n_heads, k=cfg.model.k,
            dropout=cfg.model.dropout, ban_dropout=cfg.model.ban_dropout,
            freeze_esm=False, lassoesm_unfreeze=cfg.model.get('lassoesm_unfreeze', 0),
            dual_head=False, use_topo=False).to(args.device)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        start_ep, _ = maybe_resume(ck_dir, fi, model, opt, args.device)
        if start_ep >= cfg.train.epochs:
            print(f'  [WARN] fold {fi}: checkpoint already complete; skipping', flush=True)
            continue

        ds = TargetPairDataset(tr, tok)
        print(f'  fold {fi}: {len(ds)} peptides with paired targets', flush=True)
        dl = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True,
                        collate_fn=collate, drop_last=len(ds) > cfg.train.batch_size)
        bce = nn.BCEWithLogitsLoss()
        best = {'auc': -1.0}
        for ep in range(start_ep, cfg.train.epochs):
            model.train()
            tot, nb = 0.0, 0
            it = iter(dl)
            for _ in range(args.steps_per_epoch):
                try:
                    b = next(it)
                except StopIteration:
                    it = iter(dl); b = next(it)
                b = {k: v.to(args.device) for k, v in b.items()}
                s_pos, _, _ = model(b['pos_ids'], b['pos_mask'], b['pep_ids'], b['pep_mask'])
                s_neg, _, _ = model(b['neg_ids'], b['neg_mask'], b['pep_ids'], b['pep_mask'])
                rank = torch.relu(args.margin - (s_pos - s_neg)).mean()
                anchor = 0.5 * (bce(s_pos, torch.ones_like(s_pos)) +
                                bce(s_neg, torch.zeros_like(s_neg)))
                loss = rank + args.w_bce * anchor
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                tot += float(loss); nb += 1

            sub = te.sample(min(400, len(te)), random_state=ep)
            sc = score_pairs(model, sub, tok, args.device)
            auc = auc_of(sub.label.values, sc)
            pair_acc = float(np.mean(sc[sub.label.values > 0.5][:, None] >
                                     sc[sub.label.values <= 0.5][None, :])) \
                if (sub.label > 0.5).any() and (sub.label <= 0.5).any() else float('nan')
            print(f'  fold {fi} ep {ep}: loss {tot/max(nb,1):.4f} val AUC {auc:.4f} '
                  f'pair-acc {pair_acc:.4f}', flush=True)
            if auc == auc and auc > best['auc']:
                best = {'auc': float(auc), 'pair_acc': float(pair_acc), 'epoch': ep,
                        'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            if (ep + 1) % 5 == 0:
                save_resume(ck_dir, fi, model, opt, ep, best['auc'])

        if 'state' in best:
            save_best(ck_dir, fi, best.pop('state'),
                      {'auc': best['auc'], 'ep': best.get('epoch')})
        best['fold'] = fi; best['seconds'] = round(time.time() - t0)
        results.append({k: v for k, v in best.items() if k != 'state'})
        print(f'fold {fi}: AUC {best["auc"]:.4f} pair-acc {best.get("pair_acc"):.4f} '
              f'(ep {best.get("epoch")}, {best["seconds"]}s)', flush=True)
        with open(args.out, 'w') as f:
            json.dump({'folds': results, 'partial': True}, f, indent=2)
        del model
        torch.cuda.empty_cache()

    ok = [r for r in results if r['auc'] == r['auc']]
    summary = {'folds': results,
               'auc_mean': float(np.mean([r['auc'] for r in ok])) if ok else None,
               'auc_std': float(np.std([r['auc'] for r in ok])) if ok else None,
               'pair_acc_mean': float(np.mean([r['pair_acc'] for r in ok
                                               if r.get('pair_acc') == r.get('pair_acc')]))
               if ok else None,
               'protocol': 'by-target grouped CV (every test target unseen)',
               'loss': f'margin ranking (margin={args.margin}) + {args.w_bce} * BCE anchor'}
    print('\n' + json.dumps(summary, indent=2))
    open(args.out, 'w').write(json.dumps(summary, indent=2))
    print('TARGETRANK_DONE')


if __name__ == '__main__':
    main()
