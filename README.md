# OOTY HACKATHON

Open-set biodiversity discovery backend for camera-trap images and audio. The
goal is to identify known species, flag unfamiliar biological observations for
review, reject empty/noisy observations, and mark poor-quality inputs as
ambiguous. There is no UI.

See [CONTRACT.md](./CONTRACT.md) for the shared data formats and verdict names.

## Setup

Use Python 3.12 or newer. From the repository root, create and activate a
virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The root requirements currently include the vision-side dependencies. Add the
audio-side requirements when Laptop 1's implementation is merged.

## Image data

Supply your own image dataset; it is not downloaded by the pipeline. A
class-folder dataset such as CUB-200 should look like this:

```text
data/raw/CUB/images/
  species_a/
    image_001.jpg
  species_b/
    image_002.jpg
```

For labeled runs, the first folder below `--input_dir` is used as the label.
Alternatively, pass `--metadata_csv` with a `label` column and an image key
named `path`, `filename`, or `obs_id`. Unlabeled runs can use a flat folder of
images.

An optional metadata CSV may include `site`, `camera_id` or `recorder_id`,
`timestamp`, `habitat`, and `event_id`. Supplying the same `event_id` used by
the audio manifest is the way to link an image and audio observation. Generated
stand-in event IDs are deterministic, but do not automatically match audio.

An optional taxonomy CSV can include `label`, `class`, `order`, `family`, and
`genus`. Without rank data, those lineage fields remain null rather than being
guessed.

## Run the image pipeline

Train on labeled folders, make predictions, cluster possible-novel
observations, fuse available event predictions, and write metrics:

```powershell
python -m src.run_pipeline `
  --input_dir data/raw/CUB/images `
  --mode labeled
```

BioCLIP is the default embedding model. DINOv2 can be selected with
`--backbone dinov2`; BioCLIP is still used for zero-shot taxon suggestions and
the empty-scene score.

Reuse the trained species/open-set head on new unlabeled images:

```powershell
python -m src.run_pipeline `
  --input_dir data/raw/unlabeled_images `
  --mode unlabeled `
  --model_path data/models/image_species_head.joblib
```

Unlabeled mode requires a fitted model from a labeled run. Synthetic blur,
occlusion, and darkening/noise robustness curves run by default in labeled
mode. Use `--skip_robustness` to skip this slower evaluation.

## Pipeline stages

1. **Load and split:** Reads JPG/PNG and related image formats from class
   folders or a flat directory. Optional CSV metadata is attached; missing
   values are allowed. Without real field metadata, deterministic stand-in
   site/camera/time/habitat values are generated. Class splits keep unknown
   species out of training.
2. **Check image quality:** Estimates blur using Laplacian variance and checks
   over/under-exposure. Low-quality images can be marked ambiguous.
3. **Embed and classify:** Saves raw BioCLIP (or DINOv2) vectors in NPZ format.
   A logistic-regression species head trains on the training split, with
   temperature scaling on known validation examples. BioCLIP also compares
   known-class prompts with an empty-scene prompt.
4. **Open-set decision:** Uses `src.openset.OpenSetModel` when Laptop 1's
   implementation is present. Until then, a plain k-nearest-neighbor distance
   stub is used; its metrics are not a substitute for the learned open-set
   model.
5. **Cluster novel observations:** Runs UMAP and HDBSCAN separately per
   modality because image and audio embeddings are not in a shared vector
   space. If optional clustering packages are unavailable, DBSCAN is used as
   a fallback. Dominant recorder/site/hour/habitat patterns lower cluster
   priority as possible artifacts.
6. **Fuse events:** Confidence-weights the available modality verdicts. If a
   modality is absent, it uses the one available with reduced confidence.
   Habitat and day/night priors are estimated from training metadata with
   additive smoothing, then capped before influencing known-species evidence.
7. **Prioritize review:** Priority is
   `clip(0.25*novelty + 0.15*coherence + 0.15*recurrence + 0.15*ecological_anomaly + 0.15*quality - 0.15*artifact_penalty, 0, 1)`.
   The terms make novelty and repeatable, high-quality, non-artifact signals
   more likely to be reviewed first.
8. **Evaluate:** Writes open-set metrics and synthetic robustness curves.
   Small synthetic smoke-test scores are only implementation checks, not
   biodiversity performance claims.

## Outputs

- `data/processed/image_manifest.parquet`
- `data/splits/image_splits.json`
- `data/embeddings/image/{bioclip|dinov2}.npz`
- `data/models/image_species_head.joblib`
- `outputs/predictions_image.parquet`
- `outputs/clusters.parquet`
- `outputs/fused_events.parquet`
- `outputs/metrics/image_openset.json`
- `outputs/metrics/image_robustness.json` and `.png`

When Laptop 1's audio pipeline is available, pass its artifacts using
`--audio_predictions`, `--audio_manifest`, and optionally `--audio_embeddings`.
This branch consumes those artifacts but does not process raw audio itself.

## Tests

```powershell
python -m unittest src.vision.test_splits
python -m compileall -q src
```

The split tests do not require downloading model weights or image data.
