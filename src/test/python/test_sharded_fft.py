import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sharded_fft import GPUFFT, check_result, cpu_fft, cpu_fft_parallel


class ShardedFFTTest(unittest.TestCase):
    def test_cpu_and_gpu_match_each_shard_and_complete_fft(self):
        rng = np.random.default_rng(42)
        for n in (2, 4, 16, 256, 4096):
            with self.subTest(n=n):
                signal = rng.standard_normal(n, dtype=np.float32)
                for result in (cpu_fft(signal), GPUFFT(n).run(signal)):
                    np.testing.assert_allclose(result.even, np.fft.fft(signal[::2]), rtol=2e-4, atol=0.002)
                    np.testing.assert_allclose(result.odd, np.fft.fft(signal[1::2]), rtol=2e-4, atol=0.002)
                    np.testing.assert_allclose(result.combined, np.fft.fft(signal), rtol=2e-4, atol=0.002)
                    self.assertLess(check_result(signal, result), 0.002)

    def test_rejects_bad_shapes(self):
        for signal in (np.ones(3, dtype=np.float32), np.ones(8, dtype=np.float64)):
            with self.subTest(signal=signal), self.assertRaises(ValueError):
                cpu_fft(signal)

    def test_parallel_cpu_matches_sequential(self):
        rng = np.random.default_rng(42)
        with ThreadPoolExecutor(max_workers=2) as executor:
            for n in (2, 256, 32768):
                with self.subTest(n=n):
                    signal = rng.standard_normal(n, dtype=np.float32)
                    expected = cpu_fft(signal)
                    actual = cpu_fft_parallel(signal, executor)
                    np.testing.assert_array_equal(actual.even, expected.even)
                    np.testing.assert_array_equal(actual.odd, expected.odd)
                    np.testing.assert_array_equal(actual.combined, expected.combined)
                    check_result(signal, actual)
            with self.assertRaises(ValueError):
                cpu_fft_parallel(np.ones(3, dtype=np.float32), executor)


if __name__ == "__main__":
    unittest.main()
