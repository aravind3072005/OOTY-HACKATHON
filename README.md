# OOTY HACKATHON — Audio + Open-Set Biodiversity Backend

This repository is a backend for finding known species and possible novel
biological observations in audio. It does not force unfamiliar audio into a
known species, and it rejects noise or marks poor-quality clips ambiguous.

## Quick start

```powershell
python -m pip install -r requirements.txt
python -m src.audio.run
python -m pytest -q
```

The run command creates a synthetic stand-in dataset when `data/raw/audio`
is empty. It writes:

- `outputs/predictions_audio.parquet`
- `outputs/metrics/audio_openset.json`
- `outputs/metrics/noise_snr_robustness.png`
- `data/processed/openset_model.pkl`

## Plain-English pipeline

1. **Manifest and splits:** `src/common/splits.py` sorts species names and uses
   seed 42. Known species receive train/known-validation/test-known samples.
   Unknown species are held out completely. Noise clips are kept as a separate
   audio class.
2. **Loader:** `src/audio/loaders.py` accepts WAV, MP3, and FLAC folders. It can
   use a CSV with `path` and `label`, or an unlabelled folder.
3. **Embeddings:** `src/audio/embeddings.py` caches `ids` and `emb` in the NPZ
   format required by the contract. The fallback is an FFT-based stand-in so
   the demo runs now; PANNs CNN14, BEATs, or CLAP can replace it in this module.
4. **Noise gate:** `src/audio/noise_gate.py` learns which embeddings contain
   biological audio versus noise and emits `noise_prob`.
5. **Species head:** `src/audio/species_head.py` learns only known training
   species. Temperature scaling uses known validation clips.
6. **Contrastive projection:** `src/audio/contrastive.py` trains a small
   supervised projection for a fair comparison. The ablation table keeps the
   original or projected embedding only if its test result is honest and better.
7. **Open-set model:** `src/openset/model.py` combines kNN, Mahalanobis,
   energy, and max-softmax scores. A logistic combiner is trained only on
   validation known versus validation unknown classes.
8. **Verdicts:** noise first, then low quality, then high novelty, then known
   confidence. A score in the middle is `ambiguous`.
9. **Evaluation:** `src/evaluation/` reports held-out open-set metrics,
   robustness curves, and ablations. Unknown test classes are never used to fit.

## Synthetic-data artefact

The synthetic stand-in deliberately makes recorder `R3` contain 94% clips
from `bird_00`. This gives the clustering teammate a clear recorder/label
bias to inspect. It is removed or replaced by real data before a real demo.

Real ESC-50 can be loaded as folders with animal species labels and non-animal
noise labels. Xeno-canto or another public bird set can be added as more
species folders; the manifest, split, and embedding stages require no changes.

## Unlabelled mode

Set `unlabelled=True` on `run_pipeline`, or provide a manifest and call
`run_pipeline(unlabelled=True)`. The stand-in prediction mode uses embedding
self-nearest similarity because there are no species labels to train a head.
