"""Create BioCLIP or DINOv2 image vectors and optional BioCLIP taxon suggestions."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.vision.taxonomy import resolve_taxonomy


def _prompt_label(label: str) -> str:
    """Turn common dataset folder names into readable zero-shot prompt text."""
    readable = label.rsplit(".", 1)[-1].replace("_", " ").replace("-", " ")
    return " ".join(readable.split())


def _embedding_cache_key(
    rows: List[Dict[str, Any]],
    backbone: str,
    batch_size: int,
    taxonomy: Sequence[Dict[str, Any]],
) -> str:
    """Tie resumable batches to the exact images and model/taxonomy inputs."""
    image_inputs = []
    for row in rows:
        image_path = Path(row["path"])
        stat = image_path.stat()
        image_inputs.append((
            str(row["obs_id"]),
            str(image_path.resolve()),
            stat.st_size,
            stat.st_mtime_ns,
        ))
    payload = json.dumps({
        "backbone": backbone,
        "batch_size": batch_size,
        "model": "imageomics/bioclip",
        "images": image_inputs,
        "taxonomy": taxonomy,
    }, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _open_clip_backend(device: str) -> Tuple[Any, Any, Any, Any]:
    """Load the published BioCLIP checkpoint through open_clip."""
    try:
        import open_clip
        import torch
    except ImportError as exc:
        raise ImportError(
            "BioCLIP embeddings require torch and open_clip_torch. "
            "Install the project's image-model dependencies first."
        ) from exc
    model, _, preprocess = open_clip.create_model_and_transforms(
        "hf-hub:imageomics/bioclip"
    )
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
    model = model.to(device).eval()
    return model, preprocess, tokenizer, torch


def _dinov2_backend(device: str) -> Tuple[Any, Any, Any]:
    """Load DINOv2 from Transformers without changing the saved embedding scale."""
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as exc:
        raise ImportError(
            "DINOv2 requires torch and transformers. Install the optional vision dependencies."
        ) from exc
    model_name = "facebook/dinov2-base"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    return model, processor, torch


def create_image_encoder(backbone: str, device: Optional[str] = None) -> Any:
    """Create a reusable callable for embedding original or synthetically altered images."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Image embedding requires PyTorch.") from exc
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if backbone == "bioclip":
        model, preprocess, _, torch = _open_clip_backend(selected_device)

        def encode(images: Sequence[Image.Image]) -> np.ndarray:
            batch = torch.stack([preprocess(image.convert("RGB")) for image in images]).to(selected_device)
            with torch.no_grad():
                vectors = model.encode_image(batch).float()
            return vectors.cpu().numpy().astype(np.float32, copy=False)

        return encode
    if backbone == "dinov2":
        model, processor, torch = _dinov2_backend(selected_device)

        def encode(images: Sequence[Image.Image]) -> np.ndarray:
            inputs = processor(images=[image.convert("RGB") for image in images], return_tensors="pt").to(selected_device)
            with torch.no_grad():
                output = model(**inputs)
                pooled = output.pooler_output if output.pooler_output is not None else output.last_hidden_state[:, 0]
            return pooled.float().cpu().numpy().astype(np.float32, copy=False)

        return encode
    raise ValueError("backbone must be 'bioclip' or 'dinov2'.")


def embed_images(
    rows: List[Dict[str, Any]],
    output_path: Path,
    backbone: str = "bioclip",
    batch_size: int = 16,
    device: Optional[str] = None,
    taxonomy_csv: Optional[Path] = None,
    candidate_labels: Optional[Sequence[str]] = None,
    taxonomy_cache_path: Optional[Path] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Embed images in manifest order and attach BioCLIP's nearest taxon suggestion."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Image embedding requires PyTorch.") from exc

    if not rows:
        raise ValueError("Cannot embed an empty image manifest.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if selected_device == "cpu":
        torch.set_num_threads(min(os.cpu_count() or 1, 8))
    labels = sorted(set(candidate_labels or (
        str(row["label"]) for row in rows if row.get("label")
    )))
    cache_path = taxonomy_cache_path or Path(output_path).parent / "image_taxonomy.csv"
    taxonomy = resolve_taxonomy(labels, cache_path=cache_path, taxonomy_csv=taxonomy_csv)
    tax_predictions: List[Dict[str, Any]] = [
        {"obs_id": row["obs_id"], "lineage": {
            "class": None, "order": None, "family": None, "genus": None,
        }, "lineage_match_level": None, "empty_scene_prob": 0.0}
        for row in rows
    ]

    vectors: List[np.ndarray] = []
    if backbone == "bioclip":
        model, preprocess, tokenizer, torch = _open_clip_backend(selected_device)
        prompts = [f"a photograph of {_prompt_label(str(item['label']))}" for item in taxonomy]
        prompts.append("an empty scene with no animal visible")
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        cache_root = target.parent / f".{target.stem}_chunks" / _embedding_cache_key(
            rows, backbone, batch_size, taxonomy
        )
        cache_root.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            text = tokenizer(prompts).to(selected_device)
            text_features = model.encode_text(text).float()
            text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            for start in range(0, len(rows), batch_size):
                batch_rows = rows[start:start + batch_size]
                chunk_path = cache_root / f"{start:08d}.npz"
                expected_ids = np.asarray([row["obs_id"] for row in batch_rows], dtype=str)
                if chunk_path.is_file():
                    with np.load(chunk_path, allow_pickle=False) as chunk:
                        chunk_ids = chunk["ids"].astype(str)
                        if not np.array_equal(chunk_ids, expected_ids):
                            raise RuntimeError(f"Embedding checkpoint IDs do not match: {chunk_path}")
                        features_np = chunk["emb"].astype(np.float32, copy=True)
                        batch_predictions = json.loads(str(chunk["tax_predictions"].item()))
                        if len(batch_predictions) != len(batch_rows):
                            raise RuntimeError(f"Embedding checkpoint predictions are incomplete: {chunk_path}")
                else:
                    images = []
                    for row in batch_rows:
                        with Image.open(row["path"]) as image:
                            images.append(preprocess(image.convert("RGB")))
                    pixels = torch.stack(images).to(selected_device)
                    features = model.encode_image(pixels).float()
                    features_np = features.cpu().numpy().astype(np.float32, copy=False)
                    image_features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    logits = 100.0 * image_features @ text_features.T
                    probabilities = logits.softmax(dim=-1).cpu().numpy()
                    batch_predictions = []
                    for offset, probs in enumerate(probabilities):
                        best = int(np.argmax(probs[:-1])) if taxonomy else -1
                        if best >= 0:
                            chosen = taxonomy[best]
                            lineage = {
                                "class": chosen["class"], "order": chosen["order"],
                                "family": chosen["family"], "genus": chosen["genus"],
                            }
                            matched = next(
                                (rank for rank in ("genus", "family", "order", "class")
                                 if lineage[rank]),
                                None,
                            )
                        else:
                            lineage, matched = {
                                "class": None, "order": None, "family": None, "genus": None,
                            }, None
                        batch_predictions.append({
                            "obs_id": batch_rows[offset]["obs_id"],
                            "lineage": lineage,
                            "lineage_match_level": matched,
                            "empty_scene_prob": float(probs[-1]),
                            "taxon_suggestion": taxonomy[best]["label"] if best >= 0 else None,
                            "taxon_suggestion_prob": float(probs[best]) if best >= 0 else 0.0,
                        })
                    temporary_path = chunk_path.with_suffix(".tmp")
                    with temporary_path.open("wb") as stream:
                        np.savez(
                            stream,
                            ids=expected_ids,
                            emb=features_np,
                            tax_predictions=np.asarray(json.dumps(batch_predictions)),
                        )
                    os.replace(temporary_path, chunk_path)
                vectors.append(features_np)
                tax_predictions[start:start + len(batch_predictions)] = batch_predictions
    elif backbone == "dinov2":
        model, processor, torch = _dinov2_backend(selected_device)
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                batch_rows = rows[start:start + batch_size]
                images = []
                for row in batch_rows:
                    with Image.open(row["path"]) as image:
                        images.append(image.convert("RGB"))
                inputs = processor(images=images, return_tensors="pt").to(selected_device)
                output = model(**inputs)
                pooled = output.pooler_output if output.pooler_output is not None else output.last_hidden_state[:, 0]
                vectors.append(pooled.float().cpu().numpy().astype(np.float32, copy=False))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Taxonomic hints still come from BioCLIP, even when DINOv2 supplies
        # the general-purpose vectors used by the species head.
        tax_model, tax_preprocess, tokenizer, torch = _open_clip_backend(selected_device)
        prompts = [f"a photograph of {_prompt_label(str(item['label']))}" for item in taxonomy]
        prompts.append("an empty scene with no animal visible")
        with torch.no_grad():
            text = tokenizer(prompts).to(selected_device)
            text_features = tax_model.encode_text(text).float()
            text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            for start in range(0, len(rows), batch_size):
                batch_rows = rows[start:start + batch_size]
                images = []
                for row in batch_rows:
                    with Image.open(row["path"]) as image:
                        images.append(tax_preprocess(image.convert("RGB")))
                pixels = torch.stack(images).to(selected_device)
                features = tax_model.encode_image(pixels).float()
                features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                probabilities = (100.0 * features @ text_features.T).softmax(dim=-1).cpu().numpy()
                for offset, probs in enumerate(probabilities):
                    best = int(np.argmax(probs[:-1])) if taxonomy else -1
                    chosen = taxonomy[best] if best >= 0 else None
                    lineage = {
                        "class": chosen["class"] if chosen else None,
                        "order": chosen["order"] if chosen else None,
                        "family": chosen["family"] if chosen else None,
                        "genus": chosen["genus"] if chosen else None,
                    }
                    matched = next(
                        (rank for rank in ("genus", "family", "order", "class") if lineage[rank]),
                        None,
                    )
                    tax_predictions[start + offset] = {
                        "obs_id": batch_rows[offset]["obs_id"],
                        "lineage": lineage,
                        "lineage_match_level": matched,
                        "empty_scene_prob": float(probs[-1]),
                        "taxon_suggestion": chosen["label"] if chosen else None,
                        "taxon_suggestion_prob": float(probs[best]) if best >= 0 else 0.0,
                    }
    else:
        raise ValueError("backbone must be 'bioclip' or 'dinov2'.")

    embeddings = np.concatenate(vectors, axis=0).astype(np.float32, copy=False)
    if embeddings.shape[0] != len(rows):
        raise RuntimeError("Embedding count does not match manifest row count.")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Keep raw model vectors in the file; every consumer normalizes its own copy.
    temporary_target = target.with_name(target.name + ".tmp")
    with temporary_target.open("wb") as stream:
        np.savez(
            stream,
            ids=np.asarray([row["obs_id"] for row in rows], dtype=str),
            emb=embeddings,
        )
    os.replace(temporary_target, target)
    return embeddings, tax_predictions


if __name__ == "__main__":
    print("Call embed_images(rows, Path('data/embeddings/image/bioclip.npz')).")
