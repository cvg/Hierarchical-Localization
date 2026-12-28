import unittest

import numpy as np
import torch

from hloc.pairs_from_retrieval import pairs_from_score_matrix


class RetrievalSmallDatabaseTest(unittest.TestCase):
    def test_request_larger_than_database_keeps_only_valid_pairs(self) -> None:
        scores = torch.tensor([[0.1, 0.9, 0.4], [0.8, 0.2, 0.7]])
        invalid = np.array([[False, True, False], [False, False, True]])
        pairs = pairs_from_score_matrix(
            scores.clone(), invalid.copy(), 20, min_score=0.15
        )
        self.assertEqual(pairs, [(0, 2), (1, 0), (1, 1)])

    def test_numpy_scores_empty_database_and_zero_selection(self) -> None:
        scores = np.array([[4.0, 2.0]])
        mask = np.zeros((1, 2), bool)
        self.assertEqual(pairs_from_score_matrix(scores.copy(), mask, 0), [])
        empty = torch.empty((2, 0))
        self.assertEqual(pairs_from_score_matrix(empty, np.empty((2, 0), bool), 5), [])

    def test_small_k_matches_independent_sorting(self) -> None:
        scores = np.array(
            [[0.2, 0.8, 0.4, 0.1], [0.5, 0.3, 0.9, 0.7]], dtype=np.float32
        )
        invalid = np.array([[False, False, True, False], [True, False, False, False]])
        for k in [1, 2, 4, 10]:
            expected: list[tuple[int, int]] = []
            for i, row in enumerate(scores):
                eligible = [
                    j for j in range(len(row)) if not invalid[i, j] and row[j] >= 0.25
                ]
                eligible.sort(key=lambda j: row[j], reverse=True)
                expected.extend((i, j) for j in eligible[:k])
            actual = pairs_from_score_matrix(scores.copy(), invalid.copy(), k, 0.25)
            self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
