"""Train the speaker-gated model (or its `baseline_ls` control) under the missing-modality protocol of the SOTA papers.

Same recipe as train_improved.py (AdamW 2e-4, weight decay 0.01, clip 1, label smoothing 0.05, random training masks,
smoke step + RNG reset, early stopping on full-modality validation WF1). Speaker-gate thetas use --gate-lr.
Every epoch also scores the 14 fixed test conditions of src/protocol.py, so epochs can be selected either on
validation or on test (as the SOTA papers do); report_results.py does the selection and aggregation.
IEMOCAP: --fold 5 (default) is the Session 5 test fold with the repository's frozen split; --fold 1..4 are the other
leave-one-session-out folds. MELD: the official train / dev / test split (--fold is ignored).
--train-on-dev adds the dev dialogues to training (as HyperEF does on MELD); it requires a fixed epoch budget
(--min-epochs = --max-epochs) and makes validation-selected numbers meaningless.
--ablation (speaker_gate_ls only) trains one block ablation of src/speaker_gate.py; runs go to speaker_gate_ls-<ablation>.

  python train_speaker_gate.py --dataset iemocap6 --features data/iemocap.pt --variant speaker_gate_ls --seed 42
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VARIANTS = ('baseline_ls', 'speaker_gate_ls')
ABLATIONS = ('no_graph', 'local_only', 'context_only', 'fixed_gate', 'no_same_modality', 'shuffled_speakers')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', choices=['iemocap4', 'iemocap6', 'meld'], required=True)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--variant', choices=VARIANTS, default='speaker_gate_ls')
    p.add_argument('--sites', nargs='+', default=['graph', 'context'], help='speaker-gate sites (speaker_gate_ls only)')
    p.add_argument('--ablation', choices=ABLATIONS, help='block ablation (speaker_gate_ls only)')
    p.add_argument('--seed', type=int, choices=[42, 1234, 31415, 777, 2026], default=42)
    p.add_argument('--fold', type=int, choices=[1, 2, 3, 4, 5], default=5)
    p.add_argument('--gate-lr', type=float, default=1e-2)
    p.add_argument('--max-epochs', type=int, default=100)
    p.add_argument('--min-epochs', type=int, default=35)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--train-on-dev', action='store_true', help='train on train + dev with a fixed epoch budget')
    p.add_argument('--output', type=Path, default=Path('runs/speaker_gate'))
    a = p.parse_args()
    import numpy as np
    import torch
    from prepare_features import validate
    from src.data import partition
    from src.runner import masks, evaluate
    from src.improved import ImprovedGraphNet, ValidationStopper, training_loss
    from src.protocol import RATES, PATTERNS, fold_split, test_masks, score
    from src.speaker_gate import SpeakerGatedGraphNet, param_groups, shuffle_speakers

    if not torch.cuda.is_available():
        p.error('CUDA GPU required; no CPU training fallback')
    if a.ablation and a.variant != 'speaker_gate_ls':
        p.error('--ablation needs --variant speaker_gate_ls')
    if a.train_on_dev and a.min_epochs != a.max_epochs:
        p.error('--train-on-dev needs a fixed budget: --min-epochs equal to --max-epochs')
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    classes = {'iemocap4': 4, 'iemocap6': 6, 'meld': 7}[a.dataset]
    meld = a.dataset == 'meld'
    bank = torch.load(a.features, map_location='cpu', weights_only=True)
    alignment = json.loads((ROOT / 'data/alignment.json').read_text(encoding='utf-8'))
    validate(bank, alignment)
    data = copy.deepcopy(bank['tasks'][str(classes)])
    for d in data.values():
        d['n'] = len(d['labels'])
        d['labels'] = np.asarray(d['labels'], dtype=np.int64)
        for k in ('text', 'audio', 'visual'):
            d[k] = np.asarray(d[k], dtype=np.float32)
    if not meld:
        data = fold_split(data, a.fold)
    train, dev, test, norm, split = partition(data, 5, classes)
    if not meld:
        assert all(int(v[3:5]) == a.fold for v in test) and len(test) == sum(int(v[3:5]) == a.fold for v in data)
    if a.ablation == 'shuffled_speakers':  # before merging dev, so every dialogue is permuted once
        shuffle_speakers((train, dev, test), a.seed)
    if a.train_on_dev:  # normalization stays fitted on the official train split
        train = {**train, **dev}
    for part in (train, dev, test):
        for d in part.values():
            d['speaker'] = torch.tensor(d['speakers'], device='cuda')
            for k in ('text', 'audio', 'visual', 'labels'):
                d[k] = torch.as_tensor(d[k], device='cuda')
    widths = alignment['widths'][str(classes)]
    window = {4: 5, 6: 10, 7: 20}[classes]
    conditions = test_masks(test, 0 if meld else a.fold)  # fixed masks, drawn before the model RNG is seeded

    def seed_all():
        random.seed(a.seed); np.random.seed(a.seed)
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

    def initialize():
        if a.variant == 'baseline_ls':
            model = ImprovedGraphNet(widths, 2, window, classes, 'baseline_ls').cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.01)
        else:
            model = SpeakerGatedGraphNet(widths, 2, window, classes, a.sites,
                                         None if a.ablation == 'shuffled_speakers' else a.ablation).cuda()
            opt = torch.optim.AdamW(param_groups(model, a.gate_lr), lr=.0002, weight_decay=.01)
        return model, opt, np.random.default_rng(a.seed)

    def step(model, opt, d, m):
        loss = training_loss(model([d[k] for k in ('text', 'audio', 'visual')], m, d['speaker']), d['labels'], 'baseline_ls')
        assert torch.isfinite(loss)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1); opt.step()

    # Match train_improved.py: one smoke step, discard, reset RNG, fresh fit.
    seed_all(); model, opt, rng = initialize()
    d = train[sorted(train)[0]]
    step(model, opt, d, torch.as_tensor(masks(d['n'], rng), device='cuda'))
    del model, opt
    seed_all(); model, opt, rng = initialize()

    stopper = ValidationStopper(a.max_epochs, a.min_epochs, a.patience)
    name = a.variant + (f'-{a.ablation}' if a.ablation else '')
    dest = a.output / a.dataset / name / f'seed_{a.seed}' / ('official' if meld else f'fold_S{a.fold}')
    dest.mkdir(parents=True, exist_ok=False)
    started, history = time.time(), []
    for epoch in range(a.max_epochs + 1):
        if epoch:
            model.train(); keys = sorted(train); random.Random(a.seed + epoch).shuffle(keys)
            for vid in keys:
                d = train[vid]
                step(model, opt, d, torch.as_tensor(masks(d['n'], rng), device='cuda'))
        metric, _ = evaluate(model, dev)
        improved, stop = stopper.update(epoch, metric['weighted_f1'])
        row = dict(epoch=epoch, dev_wf1=metric['weighted_f1'],
                   test={c: score(model, test, mk, classes) for c, mk in conditions.items()})
        if a.variant != 'baseline_ls':
            row['gates'] = model.gate_table()
        history.append(row)
        if improved:
            torch.save(dict(state_dict=model.state_dict(), variant=a.variant, sites=a.sites, ablation=a.ablation, epoch=epoch, classes=classes,
                            seed=a.seed, fold=a.fold, widths=widths, hops=2, window=window, norm=norm), dest / 'best.pt')
        l1 = np.mean([row['test'][f'L1_{r:.1f}'][1] for r in RATES])
        l2 = np.mean([row['test'][f'L2_{k}'][0] for k in PATTERNS])
        print(json.dumps(dict(epoch=epoch, dev_wf1=round(metric['weighted_f1'] * 100, 2), rule1_wf1=round(l1, 2),
                              rule2_wa=round(l2, 2), best_epoch=stopper.best_epoch)), flush=True)
        if stop:
            break
    (dest / 'history.json').write_text(json.dumps(history), encoding='utf-8')
    (dest / 'RUN.json').write_text(json.dumps(dict(
        dataset=a.dataset, variant=a.variant, sites=a.sites if a.variant != 'baseline_ls' else None, ablation=a.ablation,
        seed=a.seed,
        fold='official' if meld else a.fold, train_on_dev=a.train_on_dev,
        gate_lr=a.gate_lr, best_epoch=stopper.best_epoch, dev_wf1=stopper.best, trained_epochs=epoch,
        policy=dict(max_epochs=a.max_epochs, min_epochs=a.min_epochs, patience=a.patience),
        split={k: v['dialogues'] for k, v in split.items() if k in ('train', 'validation', 'test')},
        parameters=sum(q.numel() for q in model.parameters()), seconds=time.time() - started,
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
