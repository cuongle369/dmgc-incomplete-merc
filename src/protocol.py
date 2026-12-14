"""Missing-modality benchmark protocol used by the SOTA papers (GCNet, SDR-GNN, MoMKE, HARDY-MER, PriMD).

- LOSO folds: fold k tests on IEMOCAP session k. Fold 5 keeps the repository's frozen train/dev split; other folds take
  dev = round(10%) of the remaining dialogues, drawn with default_rng(42) from the sorted list.
- Rule 1: random missing rate eta in {0.0, ..., 0.7}, CPM mask (each utterance keeps >= 1 modality). Report the
  average over the 8 rates.
- Rule 2: one fixed modality subset for the whole test set (A, T, V, TA, AV, TV). Report WA (= accuracy) and UA.
Test masks are fixed per (fold, rate) so every model sees the same masks.
"""
import numpy as np
import torch
from numpy.random import randint
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import OneHotEncoder

RATES = [r / 10 for r in range(8)]
PATTERNS = {'A': [0, 1, 0], 'T': [1, 0, 0], 'V': [0, 0, 1], 'TA': [1, 1, 0], 'AV': [0, 1, 1], 'TV': [1, 0, 1]}  # [T, A, V]


def fold_split(data, fold):
    """Relabel d['split'] for a LOSO fold (session = dialogue id characters 3-4, e.g. Ses05...)."""
    if fold == 5:
        return data
    test = sorted(v for v in data if int(v[3:5]) == fold)
    pool = sorted(v for v in data if int(v[3:5]) != fold)
    dev = set(np.asarray(pool)[np.random.default_rng(42).choice(len(pool), round(0.1 * len(pool)), replace=False)].tolist())
    for v, d in data.items():
        d['split'] = 'test' if v in test else ('dev' if v in dev else 'train')
    return data


def cpm_mask(view_num, input_len, missing_rate):
    """CPM missing-view mask, copied from GCNet / SDR-GNN (train.py `random_mask`): every row keeps >= 1 view."""
    one_rate = 1 - missing_rate
    if one_rate <= (1 / view_num):
        enc = OneHotEncoder(categories=[np.arange(view_num)])
        return enc.fit_transform(randint(0, view_num, size=(input_len, 1))).toarray()
    if one_rate == 1:
        return randint(1, 2, size=(input_len, view_num))
    alldata_len = max(input_len, 32)
    error = 1
    while error >= 0.005:
        enc = OneHotEncoder(categories=[np.arange(view_num)])
        view_preserve = enc.fit_transform(randint(0, view_num, size=(alldata_len, 1))).toarray()
        one_num = view_num * alldata_len * one_rate - alldata_len
        ratio = one_num / (view_num * alldata_len)
        matrix_iter = (randint(0, 100, size=(alldata_len, view_num)) < int(ratio * 100)).astype(int)
        a = np.sum(((matrix_iter + view_preserve) > 1).astype(int))
        one_num_iter = one_num / (1 - a / one_num)
        ratio = one_num_iter / (view_num * alldata_len)
        matrix_iter = (randint(0, 100, size=(alldata_len, view_num)) < int(ratio * 100)).astype(int)
        matrix = ((matrix_iter + view_preserve) > 0).astype(int)
        ratio = np.sum(matrix) / (view_num * alldata_len)
        error = abs(one_rate - ratio)
    return matrix[:input_len, :]


def test_masks(test, fold):
    """{condition: {dialogue: mask [n, 3]}} for 'L1_<rate>' and 'L2_<subset>'. Call before seeding the model RNG."""
    vids = sorted(test)
    out = {}
    for r in RATES:
        np.random.seed(1000 + 100 * fold + round(r * 10))
        mm = cpm_mask(3, sum(test[v]['n'] for v in vids), r).astype(np.float32)
        per, i = {}, 0
        for v in vids:
            per[v] = mm[i:i + test[v]['n']]
            i += test[v]['n']
        out[f'L1_{r:.1f}'] = per
    for k, pat in PATTERNS.items():
        out[f'L2_{k}'] = {v: np.tile(np.asarray(pat, dtype=np.float32), (test[v]['n'], 1)) for v in vids}
    return out


def score(model, part, masks, classes, device='cuda'):
    """[accuracy, weighted F1, unweighted accuracy (macro recall)] in %, one condition."""
    ys, ps = [], []
    model.eval()
    with torch.no_grad():
        for v in sorted(part):
            d = part[v]
            out = model([d[k] for k in ('text', 'audio', 'visual')], torch.as_tensor(masks[v], device=device), d['speaker'])
            ps.append(out['logits'].argmax(-1).cpu().numpy())
            ys.append(d['labels'].cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return [accuracy_score(y, p) * 100, f1_score(y, p, average='weighted', zero_division=0) * 100,
            recall_score(y, p, labels=list(range(classes)), average='macro', zero_division=0) * 100]
