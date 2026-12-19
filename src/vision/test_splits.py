"""Regression tests for deterministic per-class sample allocation."""

import unittest
from pathlib import Path

from src.vision.loader import _split_class_samples


class SampleSplitTests(unittest.TestCase):
    def test_six_samples_include_validation_and_test_observations(self) -> None:
        paths = [Path(f"bird_{index}.jpg") for index in range(6)]
        first = _split_class_samples(paths, seed=42)
        second = _split_class_samples(paths, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(
            {split: list(first.values()).count(split) for split in ("train", "val_known", "test_known")},
            {"train": 4, "val_known": 1, "test_known": 1},
        )

    def test_tiny_classes_keep_training_data_without_empty_splits(self) -> None:
        three = _split_class_samples([Path(f"bird_{i}.jpg") for i in range(3)], seed=42)
        two = _split_class_samples([Path(f"bird_{i}.jpg") for i in range(2)], seed=42)

        self.assertEqual(set(three.values()), {"train", "val_known", "test_known"})
        self.assertEqual(set(two.values()), {"train", "val_known"})


if __name__ == "__main__":
    unittest.main()
