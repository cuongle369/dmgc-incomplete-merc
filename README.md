# DMGC: A Lightweight Speaker-Gated Graph for Incomplete Multimodal Emotion Recognition in Conversation

Code for the paper **"A Lightweight Speaker-Gated Graph for Incomplete Multimodal Emotion Recognition in Conversation"**, accepted at **ICEIC 2027** (Fukuoka, Japan, January 24–27, 2027).

Huynh Duc Le†, Cuong Vu Nam Le†, Tat Ly Nguyen†, Nhut Minh Nguyen, Anh Nguyen Truc Mai, Duc Ngoc Minh Dang\*
FPT University, Ho Chi Minh City. † equal contribution, \* corresponding author.

Emotion recognition in conversation (ERC) usually assumes that text, audio and video are available for every utterance. In practice a microphone fails, a face leaves the frame, or a transcript is missing. DMGC handles missing modalities **without reconstructing them**:

- **Observed-only modality graph.** Each modality of each utterance is a node. Only observed nodes send messages, so missing inputs never contribute fabricated evidence. Same-modality edges link utterances across turns.
- **42-parameter speaker gate.** Every graph and readout edge is reweighted by whether its two utterances share a speaker: w = 2σ(θ) ∈ (0, 2), indexed by modality pair and same/different speaker. There is no speaker embedding, and θ = 0 gives exactly the model without the gate.
- **Local + Context heads.** Each utterance is predicted from its own observed modalities and from its neighbours. A gate conditioned on the availability mask fuses the two predictions.
- **0.43M trainable parameters**, a single cross-entropy loss, and no reconstruction objective.

## Results

Protocol of the paper:
- IEMOCAP: Session 5 held out for test, with a fixed train/validation split of Sessions 1–4. MELD: official split.
- Test masks at random missing rates η = 0.1–0.7 (CPM masks of GCNet / SDR-GNN); every utterance keeps at least one modality.
- One checkpoint per run, selected on full-modality validation WF1.
- Mean over 5 seeds (42, 1234, 31415, 777, 2026). † = re-run with the same features, masks, seeds and selection rule.

**Average over η = 0.1–0.7 (%)**

| Method | Params | IEMOCAP-4 Acc | IEMOCAP-4 WF1 | IEMOCAP-6 Acc | IEMOCAP-6 WF1 |
|---|---:|---:|---:|---:|---:|
| MoMKE† | 5.40M | 74.49 | 74.36 | 55.34 | 54.91 |
| GCNet† | 34.14M | 79.25 | 79.20 | 53.01 | 50.93 |
| SDR-GNN† | 56.66M | 80.97 | 80.92 | 58.89 | 58.32 |
| **DMGC** | **0.43M** | **82.09** | **82.04** | **64.97** | **64.64** |

On MELD, DMGC averages 58.56 Acc and 55.96 WF1. Per-rate results and published (not re-run) baselines are in Table II of the paper.

**Cost on IEMOCAP-6** (inference time on a Tesla T4, excluding feature extraction):

| Model | Params | MFLOPs / utterance | ms / utterance |
|---|---:|---:|---:|
| MoMKE† | 5.40M | 28.63 | 0.47 |
| GCNet† | 34.14M | 56.12 | 0.35 |
| SDR-GNN† | 56.66M | 98.35 | 0.39 |
| **DMGC** | **0.43M** | **2.10** | **0.06** |

**Ablation on IEMOCAP** (Avg over η = 0.1–0.7)

| Variant | IE4 Acc | IE4 WF1 | IE6 Acc | IE6 WF1 |
|---|---:|---:|---:|---:|
| DMGC (full) | 82.09 | 82.04 | 64.97 | 64.64 |
| w/o speaker gate | 80.35 | 80.23 | 63.31 | 62.90 |
| w/ shuffled speakers | 80.77 | 80.68 | 62.64 | 62.38 |
| w/o same-modality edges | 81.76 | 81.72 | 64.54 | 64.52 |
| Local head only | 66.46 | 66.72 | 50.65 | 50.44 |
| Context head only | 81.37 | 81.25 | 65.43 | 64.58 |

- The speaker gate adds about 1.8 Avg WF1.
- Most of that gain disappears when speaker labels are shuffled within each dialogue. The gain therefore comes from the speaker relation, not from the extra parameters.

Full tables, including fixed-subset results (WA / UA), per-seed statistics and paired t-tests, are in [`results/`](results/).
- [`speaker_gate_session5.md`](results/speaker_gate_session5.md): IEMOCAP main results.
- [`speaker_gate_ablation_session5.md`](results/speaker_gate_ablation_session5.md): ablations.
- [`speaker_gate_meld_train.md`](results/speaker_gate_meld_train.md): MELD.
- [`paper_numbers_validation.md`](results/paper_numbers_validation.md): baselines and ablations side by side.

The paper's Avg is the mean of the per-rate rows 0.1–0.7. The "mean of 8 rates" rows in these reports also include η = 0.0.

## Reproduce

**Setup.** Python 3.10+, CUDA-enabled PyTorch, an NVIDIA GPU.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

**Features.** Download the authors' pre-extracted features as described in [`data/README.md`](data/README.md), then convert them:

```bash
python prepare_features.py --iemocap-archive data/raw/IEMOCAP.zip --output data/iemocap.pt
python prepare_features.py --meld-raw data/raw/MELD_features_raw1.pkl --meld-roberta data/raw/meld_features_roberta.pkl --output data/meld.pt
```

**Train and report.** `speaker_gate_ls` is DMGC; `baseline_ls` is the same network without the speaker gate.

```bash
for ds in iemocap4 iemocap6; do
  for v in baseline_ls speaker_gate_ls; do
    for s in 42 1234 31415 777 2026; do
      python train_speaker_gate.py --dataset $ds --features data/iemocap.pt --variant $v --seed $s --fold 5
    done
  done
done
python report_results.py --runs runs/speaker_gate --out results/speaker_gate_session5.md
```

**Ablations:**

```bash
python train_speaker_gate.py ... --variant speaker_gate_ls --ablation <name>
```

Available ablations: `no_graph`, `local_only`, `context_only`, `fixed_gate`, `no_same_modality`, `shuffled_speakers`.

**MELD:**

```bash
python train_speaker_gate.py --dataset meld --features data/meld.pt --variant speaker_gate_ls --seed 42 --output runs/meld_train
```

**Run time and output:**
- One IEMOCAP run takes about 2–4 minutes on a T4 or an RTX 3050.
- One MELD run takes about 15–30 minutes on a T4.
- Each run writes, for every epoch, the validation WF1 and all 14 test conditions to `history.json`, and saves the validation-selected checkpoint as `best.pt`.

## Layout

| Path | Content |
|---|---|
| `src/speaker_gate.py` | Speaker gate, block ablations, speaker shuffling |
| `src/improved.py` | Local / Context heads, mask-aware fusion, same-modality edges, label-smoothed loss, early stopping |
| `src/net.py` | Base modality graph with observed-only message passing |
| `src/protocol.py` | Session split, CPM missing masks, fixed test masks, scoring |
| `src/data.py`, `src/features.py`, `src/runner.py` | Data loading, feature checks, evaluation loop |
| `train_speaker_gate.py`, `report_results.py` | Training CLI for all experiments; result tables with paired tests |
| `prepare_features.py`, `data/` | Feature conversion and alignment manifest |
| `tests/` | Unit tests: θ = 0 equals the ungated model, masked inputs are ignored, ablation behaviour, masks |

## Contributions

This repository contains the final DMGC code of the paper.
- **Huynh Duc Le** developed the base modality graph, the Local / Context heads, and the feature pipeline (`src/net.py`, `src/improved.py`, `src/data.py`, `prepare_features.py`).
- **Cuong Vu Nam Le** developed:
  - the speaker gate and the evaluation protocol (`src/speaker_gate.py`, `src/protocol.py`, `train_speaker_gate.py`, `report_results.py`);
  - the ablation study, the MELD experiments, the baseline re-runs, and the cost measurements.

The CPM missing mask follows GCNet / SDR-GNN.

## Citation

```bibtex
@inproceedings{le2027dmgc,
  title     = {A Lightweight Speaker-Gated Graph for Incomplete Multimodal Emotion Recognition in Conversation},
  author    = {Le, Huynh Duc and Le, Cuong Vu Nam and Nguyen, Tat Ly and Nguyen, Nhut Minh and Mai, Anh Nguyen Truc and Dang, Duc Ngoc Minh},
  booktitle = {Proc. International Conference on Electronics, Information, and Communication (ICEIC)},
  year      = {2027}
}
```

## License

MIT, see [LICENSE](LICENSE).
