"""Build aligned feature banks from the original authors' feature files; no encoder execution."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import zipfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
MODS = ['text', 'audio', 'visual']


class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'builtins' and name == 'set':
            return set
        if module == 'numpy' and name in ['ndarray', 'dtype']:
            return getattr(np, name)
        if module in ['numpy.core.multiarray', 'numpy._core.multiarray'] and name == '_reconstruct':
            return np._core.multiarray._reconstruct
        if module in ['numpy.core.numeric', 'numpy._core.numeric'] and name == '_frombuffer':
            return np._core.numeric._frombuffer
        raise ValueError(f'Unsupported pickle type {module}.{name}')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def validate(bank, manifest):
    assert bank['schema'] == 'author-benchmark-bank-v2'
    for task, ds in bank['tasks'].items():
        expected = manifest['tasks'][task]
        assert list(ds) == list(expected), 'Dialogue IDs/order differ'
        for vid, d in ds.items():
            e = expected[vid]
            for k in ['utterance_ids', 'labels', 'speakers', 'split']:
                assert d[k] == e[k], (task, vid, k)
            for m, w in zip(MODS, manifest['widths'][task]):
                a = np.asarray(d[m], dtype=np.float32)
                assert a.shape == (len(d['labels']), w) and np.isfinite(a).all()
                assert hashlib.sha256(a.tobytes()).hexdigest() == e['feature_hashes'][m], (task, vid, m, 'Feature differs from published input')
        ids = [{u for d in ds.values() if d['split'] == s for u in d['utterance_ids']} for s in ['train', 'dev', 'test']]
        assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    return {t: {s: sum(len(d['labels']) for d in ds.values() if d['split'] == s) for s in ['train', 'dev', 'test']} for t, ds in bank['tasks'].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iemocap-archive', type=Path)
    p.add_argument('--meld-raw', type=Path)
    p.add_argument('--meld-roberta', type=Path)
    p.add_argument('--verify-bank', type=Path, help='Validate an already prepared, authorized feature bank')
    p.add_argument('--output', type=Path, default=Path('data/benchmark_features.pt'))
    a = p.parse_args()
    manifest = json.loads((ROOT / 'data/alignment.json').read_text(encoding='utf-8'))
    if a.verify_bank:
        bank = torch.load(a.verify_bank, map_location='cpu', weights_only=True)
        print(json.dumps(dict(verified=True, counts=validate(bank, manifest), sha256=digest(a.verify_bank))))
        return
    if not a.iemocap_archive and not (a.meld_raw and a.meld_roberta):
        p.error('Supply --iemocap-archive and/or both --meld-raw and --meld-roberta')
    tasks = {}
    sources = {}
    if a.iemocap_archive:
        sources['iemocap_archive'] = digest(a.iemocap_archive)
        if sources['iemocap_archive'] != '1d7ec40c23e2e9c14bb05d0201fad6b187b5011a7e0e80fb9332358ef63d5aeb':
            raise ValueError('IEMOCAP archive identity differs; see data/README.md')
        with zipfile.ZipFile(a.iemocap_archive) as z:
            ids, labels, speakers, _, _, _ = ArraysOnly(io.BytesIO(z.read('IEMOCAP_features_raw_6way.pkl')), encoding='latin1').load()
            for task in ['4', '6']:
                ds = {}
                for vid, e in manifest['tasks'][task].items():
                    rows = {u: i for i, u in enumerate(ids[vid])}
                    streams = {m: [] for m in MODS}
                    for u in e['utterance_ids']:
                        i = rows[u]
                        spk = speakers[vid][i]
                        assert (0 if spk == 'F' else 1) == e['speakers'][len(streams['text'])]
                        if task == '6':
                            assert {3: 0, 0: 1, 1: 2, 2: 3, 4: 4, 5: 5}[int(labels[vid][i])] == e['labels'][len(streams['text'])]
                        for m, family in [('text', 'deberta-large-4-UTT'), ('audio', 'wav2vec-large-c-UTT'), ('visual', 'manet_UTT')]:
                            name = f'features/{family}/{u}.npy' if m != 'visual' else f'features/{family}/{u}/compress_{spk}.npy'
                            streams[m].append(np.load(io.BytesIO(z.read(name)), allow_pickle=False).astype('float32'))
                    ds[vid] = {**{k: e[k] for k in ['utterance_ids', 'labels', 'speakers', 'split']}, **{m: torch.from_numpy(np.stack(v)) for m, v in streams.items()}}
                tasks[task] = ds
    if a.meld_raw or a.meld_roberta:
        if not (a.meld_raw and a.meld_roberta):
            p.error('MELD needs both feature files')
        sources.update(meld_raw=digest(a.meld_raw), meld_roberta=digest(a.meld_roberta))
        assert sources['meld_raw'] == 'd043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0'
        assert sources['meld_roberta'] == '58b2bdadc2eaec6abb40ac0cb3ffa3f31e929d636ece8197aecf1ca373a92951'
        with a.meld_raw.open('rb') as f:
            raw = ArraysOnly(f, encoding='latin1').load()
        with a.meld_roberta.open('rb') as f:
            text = ArraysOnly(f, encoding='latin1').load()
        split = {str(v): s for s, vs in [('train', text[8]), ('test', text[9]), ('dev', text[10])] for v in vs}
        ds = {}
        for vid, e in manifest['tasks']['7'].items():
            v = int(vid)
            assert list(map(int, raw[2][v])) == e['labels'] and split[vid] == e['split']
            assert np.asarray(raw[1][v]).argmax(1).tolist() == e['speakers']
            streams = dict(text=np.mean(np.stack([np.asarray(text[i][v], dtype='float32') for i in [3, 4, 5, 6]]), axis=0), audio=np.asarray(raw[4][v], dtype='float32'), visual=np.asarray(raw[5][v], dtype='float32'))
            ds[vid] = {**{k: e[k] for k in ['utterance_ids', 'labels', 'speakers', 'split']}, **{m: torch.from_numpy(v) for m, v in streams.items()}}
        tasks['7'] = ds
    bank = dict(schema='author-benchmark-bank-v2', tasks=tasks, labels=manifest['labels'], text_pooling='MELD mean4RoBERTa tensors; IEMOCAP author vector unchanged', zero_policy='retain author zeros; no inferred naturalmask')
    counts = validate(bank, manifest)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, a.output)
    audit = dict(verified=True, counts=counts, source_sha256=sources, output_sha256=digest(a.output), feature_values_equal_published=True, normalization='not applied; fit on train during training')
    a.output.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
