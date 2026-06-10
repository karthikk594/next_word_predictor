from __future__ import annotations

import unittest

import numpy as np

from src.next_word_predictor.predictor import apply_temperature, clean_text, top_candidates


class FakeTokenizer:
    index_word = {1: "hello", 2: "world", 3: "again"}


class FakeBundle:
    tokenizer = FakeTokenizer()


class PredictorHelperTests(unittest.TestCase):
    def test_clean_text_collapses_spacing(self):
        self.assertEqual(clean_text("  hello   world  "), "hello world")

    def test_apply_temperature_returns_distribution_without_padding_token(self):
        probabilities = apply_temperature(np.array([0.1, 0.3, 0.6]), temperature=1.0)
        self.assertEqual(float(probabilities[0]), 0.0)
        self.assertEqual(round(float(probabilities.sum()), 7), 1.0)

    def test_top_candidates_ignores_padding_index(self):
        candidates = top_candidates(FakeBundle(), np.array([0.9, 0.2, 0.7, 0.1]), top_k=2)
        self.assertEqual([candidate.word for candidate in candidates], ["world", "hello"])


if __name__ == "__main__":
    unittest.main()
