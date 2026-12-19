import json

from src.fusion.late_fusion import fuse_events


def test_fusion_handles_audio_only_image_only_both_and_conflict():
    observations = [
        # Audio-only event
        {
            "obs_id": "a_0001",
            "modality": "audio",
            "event_id": "evt_audio_only",
            "verdict": "known",
            "confidence": 0.80,
            "top1_species": "001.Black_footed_Albatross",
            "top1_prob": 0.90,
            "novelty_score": 0.10,
            "quality": 0.85,
            "lineage": {"class": "Aves", "family": "Diomedeidae"},
        },
        # Image-only event
        {
            "obs_id": "v_0001",
            "modality": "image",
            "event_id": "evt_image_only",
            "verdict": "possible_novel",
            "confidence": 0.70,
            "top1_species": None,
            "nearest_species": "002.Laysan_Albatross",
            "novelty_score": 0.85,
            "quality": 0.90,
            "lineage": {"class": "Aves", "family": "Diomedeidae"},
        },
        # Both agreeing
        {
            "obs_id": "a_0002",
            "modality": "audio",
            "event_id": "evt_both_agree",
            "verdict": "known",
            "confidence": 0.80,
            "top1_species": "087.Mallard",
            "top1_prob": 0.88,
            "novelty_score": 0.12,
            "quality": 0.90,
            "lineage": {"class": "Aves", "family": "Anatidae"},
        },
        {
            "obs_id": "v_0002",
            "modality": "image",
            "event_id": "evt_both_agree",
            "verdict": "known",
            "confidence": 0.90,
            "top1_species": "087.Mallard",
            "top1_prob": 0.94,
            "novelty_score": 0.08,
            "quality": 0.95,
            "lineage": {"class": "Aves", "family": "Anatidae"},
        },
        # Both conflicting (verdict and species disagree)
        {
            "obs_id": "a_0003",
            "modality": "audio",
            "event_id": "evt_conflict",
            "verdict": "known",
            "confidence": 0.60,
            "top1_species": "087.Mallard",
            "top1_prob": 0.75,
            "novelty_score": 0.20,
            "quality": 0.80,
            "lineage": {"class": "Aves", "family": "Anatidae"},
        },
        {
            "obs_id": "v_0003",
            "modality": "image",
            "event_id": "evt_conflict",
            "verdict": "possible_novel",
            "confidence": 0.85,
            "top1_species": None,
            "nearest_species": "001.Black_footed_Albatross",
            "novelty_score": 0.88,
            "quality": 0.92,
            "lineage": {"class": "Aves", "family": "Diomedeidae"},
        },
    ]

    fused = {row["event_id"]: row for row in fuse_events(observations)}
    assert set(fused) == {"evt_audio_only", "evt_image_only", "evt_both_agree", "evt_conflict"}

    assert json.loads(fused["evt_audio_only"]["modalities_present"]) == ["audio"]
    assert fused["evt_audio_only"]["conflict_flag"] is False
    assert abs(fused["evt_audio_only"]["confidence"] - 0.80 * 0.9) < 1e-6
    assert fused["evt_audio_only"]["species"] == "001.Black_footed_Albatross"

    assert json.loads(fused["evt_image_only"]["modalities_present"]) == ["image"]
    assert fused["evt_image_only"]["verdict"] == "possible_novel"
    assert fused["evt_image_only"]["species"] is None
    assert abs(fused["evt_image_only"]["confidence"] - 0.70 * 0.9) < 1e-6

    assert json.loads(fused["evt_both_agree"]["modalities_present"]) == ["audio", "image"]
    assert fused["evt_both_agree"]["conflict_flag"] is False
    assert fused["evt_both_agree"]["verdict"] == "known"
    assert fused["evt_both_agree"]["species"] == "087.Mallard"
    assert abs(fused["evt_both_agree"]["confidence"] - 0.85) < 1e-6

    assert json.loads(fused["evt_conflict"]["modalities_present"]) == ["audio", "image"]
    assert fused["evt_conflict"]["conflict_flag"] is True
    assert fused["evt_conflict"]["verdict"] == "possible_novel"
    assert fused["evt_conflict"]["species"] is None
    assert abs(fused["evt_conflict"]["confidence"] - ((0.60 + 0.85) / 2.0) * 0.8) < 1e-6
