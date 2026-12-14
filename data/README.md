# Input features and training

Clone the repository, install `requirements.txt` with CUDA-enabled PyTorch, obtain the author feature files below, then run the converter. Conversion uses CPU for array processing only; all model inference/training requires a GPU.

## 1. Obtain the original feature files

The large feature files are not redistributed in Git. Use the authors' sources and dataset access terms:

- **IEMOCAP:** [FedDISC README](https://github.com/wdqdp/FedDISC#readme), IEMOCAP feature archive ([author Google Drive link](https://drive.google.com/file/d/1Hn82-ZD0CNqXQtImd982YHHi-3gIX2G3/view)). Save as `data/raw/IEMOCAP.zip`. Expected SHA-256: `1d7ec40c23e2e9c14bb05d0201fad6b187b5011a7e0e80fb9332358ef63d5aeb`.
- **MELD:** [M3NET README, Dataset section](https://github.com/feiyuchen7/M3NET#dataset), follow its multimodal feature download. Locate `MELD_features_raw1.pkl` and `meld_features_roberta.pkl`, save under `data/raw/`. Expected SHA-256 values: `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0` and `58b2bdadc2eaec6abb40ac0cb3ffa3f31e929d636ece8197aecf1ca373a92951` respectively.

The converter rejects different archives instead of silently using different features. 

## 2. Build and verify the aligned bank

For IEMOCAP-4 and IEMOCAP-6 together:

```bash
python prepare_features.py --iemocap-archive data/raw/IEMOCAP.zip --output data/iemocap.pt
```

For MELD:

```bash
python prepare_features.py --meld-raw data/raw/MELD_features_raw1.pkl --meld-roberta data/raw/meld_features_roberta.pkl --output data/meld.pt
```

Or provide all three options to build one bank with all tasks. The converter verifies each float32 feature tensor against the committed alignment manifest, checks speaker/label order, checks disjoint IDs, preserves author zero rows, and saves `.audit.json`. The `.pt` byte hash can differ after serialization; **feature values, IDs, labels and split** are compared individually against the published inputs.

An authorized existing bank can also be validated:

```bash
python prepare_features.py --verify-bank data/iemocap.pt
```

## 3. Train

See the main [README](../README.md#reproduce): `train_speaker_gate.py --features data/iemocap.pt` (or `data/meld.pt`) validates the bank against `alignment.json` before training.

## Feature identity and splits

| Task | Text / Audio / Visual width | Train / Dev / Test |
|---|---|---|
| IEMOCAP-4 | 1024 / 512 / 1024 | 3753 / 537 / 1241 |
| IEMOCAP-6 | 1024 / 512 / 1024 | 5128 / 682 / 1623 |
| MELD-7 | 1024 / 300 / 342 | 9989 / 1109 / 2610 |

IEMOCAP uses author DeBERTa / wav2vec / MANet utterance vectors and speaker-specific visual vectors. IEMOCAP-4 uses the committed annotation-derived selection and merges excited into happy; IEMOCAP-6 keeps all 7433 author annotations including 53 disputed IDs. Test is Session 5; the development split is a fixed 10% whole-dialogue selection from Sessions 1–4, seed 42. It is not LOSO.

MELD text is the mean of the four author RoBERTa arrays; audio is OpenSmile and visual is the author DenseNet representation. Official train/dev/test counts and canonical utterance mapping are fixed in `alignment.json`. These scripts reuse pre-extracted features, not raw-media encoder training.


## Validation status

The converter is checked against the original author files and the tensor-level reference manifest. Reproducing feature values does not guarantee bitwise-identical training across PyTorch/CUDA versions; record your environment and seed.
