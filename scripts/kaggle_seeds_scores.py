"""kratosyan (EXPERIMENTS §135): the fork's neural scorer for several checkpoints of the same architecture in one pass.

The same preprocessing and formulas as neural_scores.py of the fork (imported, not copied): every usable query spectrum, candidates
of the frozen lists, score = cos / temperature + fp_score_weight * fp, mean over spectra. One row per candidate, columns
score_k / cos_k / fp_k / std_k for checkpoint k, seeds_ok per molecule.

  python seeds_scores.py <bundle with model.py, features.py, config.json> <ckpt1,ckpt2,...> <evidence.parquet> <queries.parquet> <out.parquet> [cuda]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neural_scores as NS  # noqa: E402

PARTS = ('score', 'cos', 'fp', 'std')


@torch.inference_mode()
def score(bundle, checkpoints, evidence, queries, output, device='cuda'):
    torch.set_num_threads(4)
    if device == 'cuda':
        assert torch.cuda.is_available(), 'GPU required for neural scoring'
    models = []
    for ck in str(checkpoints).split(','):
        model, feat, cfg = NS.load_model(bundle, ck, device)       # an absolute checkpoint path overrides the bundle directory
        models.append(model)
    frame = pd.read_parquet(evidence)
    q = pd.read_parquet(queries)
    q['molecule_id'] = q.molecule_id.astype(str)
    query = {mid: g for mid, g in q.groupby('molecule_id', sort=False)}
    cache, parts, errors = {}, [], 0
    for index, (mid, g) in enumerate(frame.groupby('molecule_id', sort=False)):
        g = g.sort_values('baseline_rank', kind='stable')
        out = g[['molecule_id', 'smiles']].copy()
        out['seeds_ok'] = False
        for k in range(len(models)):
            for c in PARTS:
                out[f'{c}_{k}'] = 0.0
        if bool(g.processed.iloc[0]):
            try:
                assert mid in query, mid
                records = []
                for row in query[mid].itertuples(index=False):
                    try:
                        pk, n = feat.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, cfg['max_peaks'])
                        if n < cfg['min_peaks']:
                            continue
                        m, a = feat.metadata(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
                        records.append((pk, n, m, a))
                    except (ValueError, TypeError):
                        continue
                if not records:
                    raise ValueError('No usable spectra after the training preprocessing filters')
                fp = []
                for s in g.smiles:
                    if s not in cache:
                        cache[s] = feat.structure(s, cfg['fp_bits'])[-1]
                    fp.append(cache[s])
                F = torch.tensor(np.stack(fp), device=device, dtype=torch.float32)
                batches = []
                for st in range(0, len(records), 64):
                    b = records[st:st + 64]
                    batches.append((torch.tensor(np.stack([v[0] for v in b]), device=device),
                                    torch.tensor([v[1] for v in b], device=device, dtype=torch.long),
                                    torch.tensor(np.stack([v[2] for v in b]), device=device),
                                    torch.tensor([v[3] for v in b], device=device, dtype=torch.long)))
                for k, model in enumerate(models):
                    M = model.encode_molecules(F)
                    cos_all, fp_all = [], []
                    for x, lengths, meta, adduct in batches:
                        Z, P = model.encode_spectra(x, lengths, meta, adduct)
                        cos_all.append((Z @ M.T).cpu().numpy())
                        fp_all.append((P @ F.T / cfg['fp_bits']).cpu().numpy())
                    cos, fps = np.concatenate(cos_all), np.concatenate(fp_all)
                    combined = cos / cfg['temperature'] + cfg['fp_score_weight'] * fps
                    assert np.isfinite(combined).all(), mid
                    out[f'score_{k}'], out[f'cos_{k}'] = combined.mean(0), cos.mean(0)
                    out[f'fp_{k}'], out[f'std_{k}'] = fps.mean(0), combined.std(0)
                out['seeds_ok'] = True
            except (ValueError, TypeError, AssertionError):
                errors += 1
                for k in range(len(models)):
                    for c in PARTS:
                        out[f'{c}_{k}'] = 0.0
        parts.append(out)
        if (index + 1) % 25 == 0:
            print('SEEDS SCORED', index + 1, 'molecules', flush=True)
    result = pd.concat(parts, ignore_index=True)
    assert len(result) == len(frame)
    result.to_parquet(output, index=False)
    print('SEEDS FEATURES', result.shape, 'checkpoints', len(models), 'molecules failed', errors, flush=True)


if __name__ == '__main__':
    score(*sys.argv[1:])
