# OOTY HACKATHON — Shared Contract

Open-set biodiversity discovery backend (audio + images). No UI yet.
Goal: recognise known species, flag unfamiliar-but-biological observations as
possible novel species (never force them into a known class), reject noise,
and mark low-quality cases as ambiguous. Headline = strong open-set metrics.

## 1. Verdicts (exact strings, lowercase)
known | possible_novel | noise | ambiguous

## 2. Repo layout
ooty-hackathon/
  CONTRACT.md  README.md  requirements.txt  config.yaml
  src/
    common/      (OWNER: Laptop 1) schema.py io.py splits.py taxonomy.py metrics.py
    audio/       (Laptop 1) loaders, embeddings, noise gate, species head
    openset/     (Laptop 1) scorers, learned combiner, verdict logic
    evaluation/  (Laptop 1) metrics, held-out tests, robustness curves
    vision/      (Laptop 2) loaders, embeddings, species head, quality checks
    fusion/      (Laptop 2) cross-modal fusion, ecological rescoring
    clustering/  (Laptop 2) UMAP+HDBSCAN, artefact check, priority score
    run_pipeline.py   (Laptop 2 writes at the end, calls everything)
  data/raw/ data/processed/ data/splits/ data/embeddings/   (git-ignored)
  outputs/    (git-ignored except outputs/metrics/*.json)
  tests/

Rule: only edit files in your own folders. Need a change in someone else's
folder? Message the other person, do not edit it.

## 3. Config (config.yaml)
seed: 42, unknown_class_fraction: 0.25 (half val_unknown, half test_unknown),
known sample split 70/15/15, k_neighbors: 10, target_tpr: 0.95,
cluster_min_size: 5 (tunable).

## 4. Splits (per modality, deterministic: sort class names, seed 42)
Classes -> known (75%), val_unknown (12.5%), test_unknown (12.5%).
Samples of known classes -> train / val_known / test_known (70/15/15, stratified).
Noise-class samples (audio) -> label "noise", also split train/val/test.
Unknown classes NEVER appear in training. Stored in data/splits/{modality}_splits.json.
split values: train | val_known | test_known | val_unknown | test_unknown

## 5. Manifest: data/processed/{modality}_manifest.parquet
obs_id (str, unique, "a_000123" audio / "v_000123" image), modality ("audio"|"image"),
path, label (nullable; "noise" for noise clips; null in unlabelled mode),
split (nullable in unlabelled mode), site, recorder_id, timestamp (ISO),
habitat, event_id (links audio+image captured same site within +-10 min),
quality (float 0-1, higher = better; SNR-based for audio, blur/exposure for images).
Missing metadata = null, never crash.

## 6. Embeddings: data/embeddings/{modality}/{backbone}.npz
ids (str array, same order as manifest rows used), emb (float32 [N, D]).
Primary backbones: audio = panns_cnn14 ; image = bioclip.
Optional: image = dinov2 ; audio = beats/clap. Always L2-normalise inside the
consumer, not in the file.

## 7. Per-modality predictions: outputs/predictions_{modality}.parquet
obs_id, modality, verdict, confidence (0-1, calibrated), top1_species, top1_prob,
topk (json), novelty_score (0-1, higher = more novel), score_components (json:
knn, maha, energy, msp), noise_prob, quality, nearest_species, nearest_dist,
lineage (json: class, order, family, genus; images from BioCLIP taxonomy, audio
inherited from nearest known species), lineage_match_level (e.g. "family"),
explanation (one plain-English sentence).

## 8. Fused events: outputs/fused_events.parquet
event_id, verdict, confidence, modalities_present, conflict_flag,
ecological_plausibility (0-1), species, lineage, cluster_id (nullable),
artefact_flag, priority_score (0-1), explanation.

## 9. Clusters: outputs/clusters.parquet
cluster_id, size, member_obs_ids (json), modality_mix, explained_by (e.g.
"recorder_id=R3, 94%"), artefact_score (0-1), coherence, priority_score.

## 10. Open-set interface (Laptop 1 implements in src/openset/, Laptop 2 consumes)
class OpenSetModel:
    fit(train_emb, train_labels, val_known_emb, val_unknown_emb) -> self
    score(emb, logits=None) -> dict with keys knn, maha, energy, msp, combined
        (all float arrays, higher = more novel; combined in 0-1)
    decide(emb, noise_prob, quality) -> array of verdict strings
    save(path) / load(path)
Until it exists on main, Laptop 2 uses a stub (plain kNN distance).

## 11. Metrics: outputs/metrics/{modality}_openset.json (committed)
novelty AUROC, AUPR, FPR@95TPR, unknown_recall, known_accuracy, open_set_F1,
noise_gate_F1 (audio), cluster purity + NMI on test_unknown, and robustness
curves (metric vs noise SNR / blur level).

## 12. Code rules
Beginner-friendly comments, type hints, docstrings that say WHAT and WHY.
Every module has a `if __name__ == "__main__"` demo or a tests/ file.
Fixed seeds. No hard-coded absolute paths. Commit small and often.
