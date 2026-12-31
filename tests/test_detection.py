import unittest

import torch

from watermarking.detection import permutation_test, fast_permutation_test


def null_always_higher(tokens, n, k, generator, vocab_size, null=False):
    return torch.tensor(1.0 if null else 0.0)


def constant_zero(tokens, n, k, generator, vocab_size):
    return torch.tensor(0.0)


class TestPermutationTest(unittest.TestCase):
    def test_p_value_is_never_zero(self):
        tokens = torch.tensor([0, 1, 2, 3])
        p_val = permutation_test(
            tokens, vocab_size=8, n=4, k=2, seed=1,
            test_stat=null_always_higher, n_runs=100,
        )
        self.assertAlmostEqual(float(p_val), 1.0 / 101.0, places=6)

    def test_rejects_negative_token_ids(self):
        tokens = torch.tensor([-1, 0, 1, 2])
        with self.assertRaises(ValueError):
            permutation_test(
                tokens, vocab_size=8, n=4, k=2, seed=1,
                test_stat=null_always_higher, n_runs=5,
            )

    def test_rejects_token_ids_at_or_above_vocab_size(self):
        tokens = torch.tensor([0, 1, 2, 8])
        with self.assertRaises(ValueError):
            permutation_test(
                tokens, vocab_size=8, n=4, k=2, seed=1,
                test_stat=null_always_higher, n_runs=5,
            )

    def test_accepts_valid_token_ids(self):
        tokens = torch.tensor([0, 1, 7, 3])
        p_val = permutation_test(
            tokens, vocab_size=8, n=4, k=2, seed=1,
            test_stat=null_always_higher, n_runs=5,
        )
        self.assertAlmostEqual(float(p_val), 1.0 / 6.0, places=6)


class TestFastPermutationTest(unittest.TestCase):
    def test_p_value_is_never_zero(self):
        tokens = torch.tensor([0, 1, 2, 3])
        null_results = torch.tensor([1.0, 2.0, 3.0])
        p_val = fast_permutation_test(
            tokens, vocab_size=8, n=4, k=2, seed=1,
            test_stat=constant_zero, null_results=null_results,
        )
        self.assertAlmostEqual(float(p_val), 1.0 / 4.0, places=6)

    def test_counts_null_draws_equal_to_observed(self):
        tokens = torch.tensor([0, 1, 2, 3])
        null_results = torch.tensor([0.0, 1.0])
        p_val = fast_permutation_test(
            tokens, vocab_size=8, n=4, k=2, seed=1,
            test_stat=constant_zero, null_results=null_results,
        )
        self.assertAlmostEqual(float(p_val), 2.0 / 3.0, places=6)

    def test_rejects_negative_token_ids(self):
        tokens = torch.tensor([0, -1, 2, 3])
        null_results = torch.tensor([1.0, 2.0])
        with self.assertRaises(ValueError):
            fast_permutation_test(
                tokens, vocab_size=8, n=4, k=2, seed=1,
                test_stat=constant_zero, null_results=null_results,
            )

    def test_rejects_token_ids_at_or_above_vocab_size(self):
        tokens = torch.tensor([0, 1, 2, 9])
        null_results = torch.tensor([1.0, 2.0])
        with self.assertRaises(ValueError):
            fast_permutation_test(
                tokens, vocab_size=8, n=4, k=2, seed=1,
                test_stat=constant_zero, null_results=null_results,
            )


if __name__ == '__main__':
    unittest.main()
