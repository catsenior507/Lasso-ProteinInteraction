"""Lasso peptide identification layer (integration of Prp-Lasso/LassoPeptideClassifier).

Purpose: the LPI model is trained on a fixed peptide set; for peptides never seen
before we must first decide whether a sequence is a lasso peptide at all.
This layer screens arbitrary sequences with the upstream classifier
(ESM-2 frozen -> Conv1D x3 -> Multi-Head Attention -> MLP, ~736K params) and
returns a lasso probability, so the pipeline becomes:

    arbitrary peptide -> [lasso id] -> [LPI classifier] -> [affinity regression]

The upstream repository is used unmodified; only its checkpoint is required:
    LassoPeptideClassifier/checkpoints/best_model.pt
Set env LASSOPEPTIDE_CLASSIFIER_DIR if it lives elsewhere.

Standalone usage:
    python -m lpiA.lasso_id -i peptides.fasta -o lasso_probs.csv \
        --checkpoint ../LassoPeptideClassifier/checkpoints/best_model.pt \
        --esm-model ../esm2_35M_hf
"""
import os
import sys
import numpy as np
import torch


def _clf_dir():
    d = os.environ.get('LASSOPEPTIDE_CLASSIFIER_DIR', '../LassoPeptideClassifier')
    return os.path.abspath(d)


class LassoIdentifier:
    """Wraps the upstream classifier for in-process use."""

    def __init__(self, checkpoint, esm_model=None, device='auto', max_len=100):
        clf_dir = _clf_dir()
        if clf_dir not in sys.path:
            sys.path.insert(0, clf_dir)
        from model import LassoPeptideClassifier          # upstream model definition
        from utils import load_classifier_from_checkpoint  # upstream loader
        from config import get_esm_embed_dim, get_model_info

        self.max_len = max_len
        self.device = (torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                       if device == 'auto' else torch.device(device))
        self.esm_name = esm_model or 'facebook/esm2_t12_35M_UR50D'
        self.embed_dim = get_esm_embed_dim(self.esm_name)
        self.batch = get_model_info(self.esm_name).get('batch', 4)
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.esm_name)
        self.esm = AutoModel.from_pretrained(self.esm_name).to(self.device).eval()
        for p in self.esm.parameters():
            p.requires_grad = False
        self.model = load_classifier_from_checkpoint(checkpoint, self.embed_dim, self.device)
        self.model.eval()

    @torch.no_grad()
    def _embed(self, seqs):
        """Frozen ESM-2 embeddings, matching the upstream protocol exactly.

        Upstream (utils.extract_esm2_embeddings): tokenize with padding='max_length'
        and truncation to MAX_LEN, take last_hidden_state *as-is* (CLS/EOB kept),
        then multiply by attention_mask so padded positions are exact zeros; the
        model infers its padding mask from those zero rows.
        """
        embs = []
        for i in range(0, len(seqs), self.batch):
            chunk = list(seqs[i:i + self.batch])
            enc = self.tokenizer(chunk, return_tensors='pt', padding='max_length',
                                 truncation=True, max_length=self.max_len)
            ids = enc['input_ids'].to(self.device)
            mask = enc['attention_mask'].to(self.device)
            hidden = self.esm(input_ids=ids, attention_mask=mask).last_hidden_state
            hidden = hidden * mask.unsqueeze(-1).float()   # zero out padding
            embs.append(hidden.cpu())
        return torch.cat(embs, dim=0)

    @torch.no_grad()
    def predict(self, seqs):
        """Return lasso probabilities for a list of peptide sequences."""
        if not seqs:
            return np.zeros(0, dtype=np.float32)
        embs = self._embed(list(seqs))
        probs = []
        for i in range(0, len(embs), 64):
            logits = self.model(embs[i:i + 64].to(self.device))
            probs.append(torch.sigmoid(logits).squeeze(-1).cpu().numpy())
        return np.concatenate(probs)

    def annotate(self, df, seq_col='seq', id_col='id', threshold=0.5, drop_below=False):
        """Add lasso_prob / is_lasso columns to a peptide dataframe."""
        probs = self.predict(df[seq_col].astype(str).tolist())
        out = df.copy()
        out['lasso_prob'] = probs
        out['is_lasso'] = probs >= threshold
        if drop_below:
            out = out[out['is_lasso']].reset_index(drop=True)
        return out


def main():
    import argparse
    import pandas as pd
    parser = argparse.ArgumentParser(description='Lasso peptide probability for FASTA/CSV input')
    parser.add_argument('-i', '--input', required=True, help='FASTA or CSV (id,seq)')
    parser.add_argument('-o', '--output', default='lasso_probs.csv')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--esm-model', default=None)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()

    if args.input.lower().endswith(('.fa', '.fasta', '.faa')):
        ids, seqs, cur, buf = [], [], None, []
        for line in open(args.input):
            line = line.strip()
            if line.startswith('>'):
                if cur is not None:
                    ids.append(cur); seqs.append(''.join(buf))
                cur = line[1:].split()[0]; buf = []
            elif line:
                buf.append(line)
        if cur is not None:
            ids.append(cur); seqs.append(''.join(buf))
        df = pd.DataFrame({'id': ids, 'seq': seqs})
    else:
        df = pd.read_csv(args.input)

    lid = LassoIdentifier(args.checkpoint, args.esm_model, args.device)
    out = lid.annotate(df, threshold=args.threshold)
    out.to_csv(args.output, index=False)
    n = int(out['is_lasso'].sum())
    print(f'{n}/{len(out)} sequences classified as lasso peptides '
          f'(threshold {args.threshold}); saved -> {args.output}')


if __name__ == '__main__':
    main()
