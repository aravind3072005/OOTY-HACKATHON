import numpy as np
from PIL import Image
import torch

from src.vision import embeddings


class _FakeModel:
    def __init__(self):
        self.image_calls = 0

    def encode_text(self, tokens):
        return torch.tensor([[1.0, 0.0, 0.0, 0.0]] * tokens.shape[0])

    def encode_image(self, pixels):
        self.image_calls += 1
        return torch.tensor([[1.0, 2.0, 3.0, 4.0]] * pixels.shape[0])


class _FakeTokenizer:
    def __call__(self, prompts):
        return torch.zeros((len(prompts), 1), dtype=torch.long)


def test_bioclip_embeddings_resume_from_completed_batches(tmp_path, monkeypatch):
    model = _FakeModel()
    monkeypatch.setattr(
        embeddings,
        "_open_clip_backend",
        lambda device: (
            model,
            lambda image: torch.ones((3, 2, 2)),
            _FakeTokenizer(),
            torch,
        ),
    )
    monkeypatch.setattr(
        embeddings,
        "resolve_taxonomy",
        lambda labels, **kwargs: [{
            "label": "bird",
            "class": "bird",
            "order": "Passeriformes",
            "family": "Exampleidae",
            "genus": "Example",
        }],
    )
    rows = []
    for index in range(3):
        path = tmp_path / f"bird_{index}.jpg"
        Image.new("RGB", (4, 4), color=(index, index, index)).save(path)
        rows.append({"obs_id": f"v_{index}", "path": str(path), "label": "bird"})
    output = tmp_path / "bioclip.npz"

    first_embeddings, first_taxonomy = embeddings.embed_images(
        rows, output, batch_size=2, candidate_labels=["bird"]
    )
    assert model.image_calls == 2

    second_embeddings, second_taxonomy = embeddings.embed_images(
        rows, output, batch_size=2, candidate_labels=["bird"]
    )

    assert model.image_calls == 2
    np.testing.assert_array_equal(second_embeddings, first_embeddings)
    assert second_taxonomy == first_taxonomy
    with np.load(output, allow_pickle=False) as archive:
        assert archive["ids"].tolist() == ["v_0", "v_1", "v_2"]
        np.testing.assert_array_equal(archive["emb"], first_embeddings)
