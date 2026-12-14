"""Fresh GPU training of the selected Local-Context improvements (validation only)."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['iemocap4', 'iemocap6', 'meld'], required=True)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--seed', type=int, choices=[42, 1234, 31415, 777, 2026], default=42)
    p.add_argument('--variant', choices=['baseline_ls', 'supervised_gate_ls'], default='supervised_gate_ls')
    p.add_argument('--max-epochs', type=int, default=100)
    p.add_argument('--min-epochs', type=int, default=35)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--output', type=Path, default=Path('runs/improved'))
    a = p.parse_args()
    import numpy as np
    import torch
    from prepare_features import validate, digest
    from src.data import partition
    from src.runner import masks, evaluate
    from src.improved import ImprovedGraphNet, ValidationStopper, training_loss
    stopper = ValidationStopper(a.max_epochs, a.min_epochs, a.patience)
    if not torch.cuda.is_available():
        p.error('CUDA GPU required; no CPU training fallback')
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    classes = {'iemocap4': 4, 'iemocap6': 6, 'meld': 7}[a.dataset]
    bank = torch.load(a.features, map_location='cpu', weights_only=True)
    alignment = json.loads((ROOT/'data/alignment.json').read_text(encoding='utf-8'))
    validate(bank, alignment)
    data = copy.deepcopy(bank['tasks'][str(classes)])
    for d in data.values():
        d['n'] = len(d['labels'])
        d['labels'] = np.asarray(d['labels'], dtype=np.int64)
        for k in ('text', 'audio', 'visual'):
            d[k] = np.asarray(d[k], dtype=np.float32)
    train, dev, _, norm, split = partition(data, 5, classes)
    # One dialogue at a time on GPU, including the original evaluator's accesses.
    class DialogueOnGPU(dict):
        def __getitem__(self, key):
            v = super().__getitem__(key)
            return v.to('cuda') if key in ('speaker', 'text', 'audio', 'visual', 'labels') else v
    for part in (train, dev):
        for vid, d in list(part.items()):
            d['speaker'] = torch.tensor(d['speakers'])
            for k in ('text', 'audio', 'visual', 'labels'):
                d[k] = torch.as_tensor(d[k])
            part[vid] = DialogueOnGPU(d)
    widths = alignment['widths'][str(classes)]
    window = {4: 5, 6: 10, 7: 20}[classes]
    dest = a.output/a.dataset/f'seed_{a.seed}'/a.variant
    dest.mkdir(parents=True, exist_ok=False)
    policy = dict(max_epochs=a.max_epochs, min_epochs=a.min_epochs, patience=a.patience,
                  selection='first strict maximum full-validation WF1 including epoch0')
    def seed_all():
        random.seed(a.seed); np.random.seed(a.seed)
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    def initialize():
        model = ImprovedGraphNet(widths, 2, window, classes, a.variant).cuda()
        return model, torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.01), np.random.default_rng(a.seed)
    def atomic_save(name, payload):
        path = dest/name
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            torch.save(payload, f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    # Match the audited local caller: real smoke, discard, reset RNG, fresh fit.
    seed_all(); model, opt, rng = initialize()
    d = train[sorted(train)[0]]
    m = torch.as_tensor(masks(d['n'], rng), device='cuda')
    loss = training_loss(model([d[k] for k in ('text', 'audio', 'visual')], m, d['speaker']), d['labels'], a.variant)
    opt.zero_grad(); loss.backward()
    assert all(q.grad is None or torch.isfinite(q.grad).all() for q in model.parameters())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1); opt.step()
    del model, opt
    seed_all(); model, opt, rng = initialize()
    h = hashlib.sha256()
    for name, v in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    assert len(opt.state) == 0
    (dest/'INIT.json').write_text(json.dumps(dict(seed=a.seed, variant=a.variant,
        initial_state_sha256=h.hexdigest(), optimizer_state_entries=0, warm_start=False)), encoding='utf-8')
    feature_hash = digest(a.features)
    source_hashes = {n: digest(ROOT/n) for n in ('src/net.py', 'src/improved.py', 'src/data.py', 'src/runner.py', 'train_improved.py')}
    started = time.time(); history = []
    for epoch in range(a.max_epochs+1):
        tick = time.time()
        if epoch:
            model.train(); keys = sorted(train); random.Random(a.seed+epoch).shuffle(keys)
            for vid in keys:
                d = train[vid]; m = torch.as_tensor(masks(d['n'], rng), device='cuda')
                out = model([d[k] for k in ('text', 'audio', 'visual')], m, d['speaker'])
                loss = training_loss(out, d['labels'], a.variant)
                assert torch.isfinite(loss)
                opt.zero_grad(); loss.backward()
                assert all(q.grad is None or torch.isfinite(q.grad).all() for q in model.parameters())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1); opt.step()
        metric, rows = evaluate(model, dev)
        improved, stop = stopper.update(epoch, metric['weighted_f1'])
        state = dict(state_dict=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                     architecture=a.variant, graph='modality', variant='no_recovery', same_modality=True,
                     classes=classes, seed=a.seed, widths=widths, hops=2, window=window,
                     validation=metric, norm=norm, feature_sha256=feature_hash, source_sha256=source_hashes,
                     policy=policy)
        atomic_save('latest.pt', state)
        if improved:
            atomic_save('best.pt', state)
            (dest/'dev_predictions.json').write_text(json.dumps(rows), encoding='utf-8')
        row = dict(epoch=epoch, dev_wf1=metric['weighted_f1'], best_dev_wf1=stopper.best,
                   best_epoch=stopper.best_epoch, epoch_seconds=time.time()-tick)
        history.append(row)
        with (dest/'progress.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
        if stop:
            break
    ck = torch.load(dest/'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ck['state_dict'], strict=True)
    metric, rows = evaluate(model, dev)
    fresh = ImprovedGraphNet(widths, 2, window, classes, a.variant).cuda()
    fresh.load_state_dict(ck['state_dict'], strict=True)
    _, again = evaluate(fresh, dev)
    assert metric['weighted_f1'] == stopper.best
    assert max(np.max(np.abs(np.asarray(x['probs'])-np.asarray(y['probs']))) for x, y in zip(rows, again)) == 0
    done = dict(dataset=a.dataset, seed=a.seed, architecture=a.variant, trained_epochs=epoch,
                selected_epoch=ck['epoch'], policy=policy,
                stop_reason='max_epochs' if epoch==a.max_epochs else 'patience',
                checkpoint_sha256=digest(dest/'best.pt'), parameters=sum(q.numel() for q in model.parameters()),
                validation=metric, split=split, feature_sha256=feature_hash, source_sha256=source_hashes,
                seconds=time.time()-started, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                fresh_instance_replay_maxdiff=0, test_evaluated=False, warm_start=False, resume_supported=False)
    (dest/'COMPLETE.json').write_text(json.dumps(done, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
