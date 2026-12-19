# OOTY HACKATHON — Audio + Open-Set Backend

The audio pipeline recognizes trained bird classes, flags held-out bird species
as possible novel observations, separates environmental noise, and marks poor
recordings ambiguous. It has no user interface.

## Real-data setup

1. Install the project dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Download ESC-50 from its upstream repository and extract it under
   `data/raw/esc50_source/`. Its animal classes become labels; all other
   environmental classes become the single `noise` label.

3. Optional bird expansion: set `XENO_CANTO_API_KEY` in the local environment,
   then run:

   ```powershell
   python -m src.audio.download_xenocanto
   ```

   The downloader asks for 24 South Asian species with at least 30
   Creative-Commons-licensed recordings each. It keeps recording URLs,
   recordists, and license URLs in `data/processed/xenocanto.csv`. Audio stays
   local under `data/raw/xeno_canto/`; do not redistribute recordings without
   following each recording's license.

4. Run the real-data pipeline:

   ```powershell
   python -m src.audio.run
   ```

The pipeline intentionally errors if real ESC-50 files are missing. It does
not create synthetic audio or calculate headline metrics from FFT features.
On the first run, the PANNs CNN14 label list and pretrained checkpoint are
downloaded explicitly. If a download or model load fails, the error is shown;
there is no silent fallback. PANNs inference 0.1.1 uses `wget` internally on
Windows, so this code supplies those two assets with Python's URL downloader
before importing the model.

## What each stage does

1. **Loaders and metadata:** ESC-50 and Xeno-canto provide the real audio and
   species/environment labels. `make_fake_metadata` supplies clearly
   synthetic site, recorder, timestamp, and event metadata. Audio quality is
   estimated from the real recording's short-frame signal-to-noise ratio. A
   recorder/species bias is deliberately added without changing real labels.
2. **Splits:** Classes are deterministically split into known and held-out
   species. Unknown classes are never used to fit the species classifier.
3. **PANNs CNN14:** Audio is decoded to mono, resampled to 32 kHz, split into
   overlapping 10-second windows, embedded with pretrained PANNs, and pooled.
   The NPZ cache stores unnormalized float32 features; consumers normalize.
4. **Noise gate:** Logistic regression separates noise from biological audio.
   A Platt calibrator and F1 threshold are fitted using validation examples.
5. **Species head:** One-vs-rest logistic classifiers produce independent
   sigmoid probabilities, so multiple species can be returned for an overlap.
   Temperature scaling is fit only on known validation recordings.
6. **Open-set scoring:** `OpenSetModel.score` computes kNN, shared-covariance
   Mahalanobis, energy, and max-softmax scores, and sets `combined` to the
   rank-normalised average of kNN and Mahalanobis (with no learned combiner
   weights). Known/novel decision cutoffs are calibrated solely from the
   known-class validation score distribution, selecting `target_tpr` on
   validation only from `[0.98, 0.95, 0.92, 0.90, 0.85, 0.80]`. To prevent
   unseen biological species from being prematurely discarded as noise, routing
   to `noise` requires `noise_prob >= max(val_f1_threshold, val_bio_q98)`, where `val_bio_q98` is the 98th percentile of `noise_prob` on validation biological clips (`val_known | val_unknown`) — chosen on validation only (replacing an earlier `0.90` floor that had been picked post hoc).
7. **Contrastive comparison:** a SupCon projection sees training known classes
   only and is evaluated in the ablation table. Both headline `novelty_auroc`
   and ablation `combined (with_contrastive=False)` use the exact same PANNs
   `OpenSetModel` definition.
8. **Rotation evaluation (`python -m src.evaluation.rotation_eval`):**
   Repeated leave-k-classes-out evaluation (`6` repeats × `4` disjoint folds =
   `24` rotations, `k = 3` `test_unknown`, `2` `val_unknown`, `7` `known`).
   Because the `6` repeats re-partition the same `12` species, rotations overlap
   and `std` reflects **variation across held-out class choices** rather than
   independent test sets. Unknown clustering is evaluated with HDBSCAN
   (`min_cluster_size = 5`) on L2-normalized `test_unknown` embeddings.
   - `unknown_recall_possible_novel` (headline): fraction of `test_unknown`
     flagged `possible_novel` alone.
   - `unknown_recall_possible_novel_or_ambiguous` (headline): fraction of
     `test_unknown` flagged `possible_novel` or `ambiguous`.
   - `unknown_recall_at_95tpr`: recall at the 95%-known-TPR ROC point.
   - **Scope caveat:** ESC-50 animal classes are acoustically distinct, so real
     field wildlife recordings with closely related species may score lower.
   Any noise-mixed or overlapping audio is an explicitly synthetic robustness
   stress test, not a real-data benchmark.

## Outputs

- `outputs/predictions_audio.parquet`
- `outputs/metrics/audio_rotation.json`
- `outputs/metrics/audio_rotation.png`
- `outputs/metrics/audio_openset.json`
- `outputs/metrics/noise_snr_robustness.png`

The metrics JSON identifies the dataset sources, real-audio status, embedding
model, test counts, thresholds, and contrastive ablation. Do not treat results
as representative of Ooty biodiversity unless the labels and recording
locations actually cover that region.

## Unlabelled mode

After a real-data training run, place new audio files under
`data/raw/audio/` (or provide `data/processed/unlabelled_audio.csv` with `path`
and `obs_id` columns), then run:

```powershell
python -m src.audio.run --unlabelled
```

Predictions use the saved species, noise, and open-set models; the unlabelled
files are not used to fit or recalibrate them.
