import importlib.util
import ctypes
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "opencl_matmul_ladder.py"
spec = importlib.util.spec_from_file_location("opencl_matmul_ladder", SCRIPT)
ladder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ladder)


class OpenCLLadderTest(unittest.TestCase):
    def test_small_and_unaligned_shapes(self):
        for n in (1, 17, 64):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as directory:
                csv_path = Path(directory) / "results.csv"
                rows = ladder.run_ladder(n, 1, 2, csv_path)
                self.assertEqual(rows[0][0], "0 naive")
                self.assertGreaterEqual(len(rows), 2)
                self.assertTrue(all(row[5] > 0 for row in rows))
                self.assertEqual(len(csv_path.read_text().splitlines()), len(rows) + 1)

    def test_task_manager_demo_runs_both_phases(self):
        demo = SCRIPT.with_name("opencl_task_manager_demo.py")
        result = subprocess.run(
            [sys.executable, str(demo), "--n", "17", "--seconds", "0.05", "--no-pause"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("CPU phase complete:", result.stdout)
        self.assertIn("GPU phase complete:", result.stdout)
        self.assertIn("Correctness check passed", result.stdout)

    def test_clblast_comparison(self):
        dll = Path(sys.prefix) / "CLBlast-1.5.3-Windows-x64" / "lib" / "clblast.dll"
        if not dll.is_file():
            self.skipTest("CLBlast Windows binary is not installed")
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "compare.csv"
            subprocess.run(
                [sys.executable, str(SCRIPT.with_name("opencl_blas_compare.py")),
                 "--sizes", "17", "64", "--warmup", "1", "--reps", "2",
                 "--csv", str(csv_path)],
                capture_output=True, text=True, check=True,
            )
            import csv
            with csv_path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["n"] for row in rows], ["17", "64"])
            self.assertTrue(all(float(row["gpu_end_to_end_ms"]) > 0 for row in rows))

    def test_signal_synthesis(self):
        cpu_lib = SCRIPT.parents[1] / "out" / "cpu_signal.dll"
        if not cpu_lib.is_file():
            self.skipTest("CPU signal library is not built")
        library = ctypes.CDLL(str(cpu_lib))
        function = library.signal_cpu
        ptr = ctypes.POINTER(ctypes.c_float)
        function.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_int]
        function.restype = None
        inputs = np.array([-5, -0.1, 0, 0.25, 4], dtype=np.float32)
        result = np.empty_like(inputs)
        function(inputs.ctypes.data_as(ptr), result.ctypes.data_as(ptr), inputs.size, 7)
        reference = sum(np.sin(inputs + np.float32(k) * np.float32(0.013))
                        for k in range(7))
        np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-5)
        demo = SCRIPT.with_name("opencl_signal_compare.py")
        for count, terms in ((1, 1), (257, 7), (1024, 128)):
            with self.subTest(count=count, terms=terms):
                result = subprocess.run(
                    [sys.executable, str(demo), "--count", str(count), "--terms", str(terms),
                     "--warmup", "1", "--reps", "1", "--cpu-library", str(cpu_lib)],
                    capture_output=True, text=True, check=True,
                )
                self.assertIn("Max absolute diff:", result.stdout)


if __name__ == "__main__":
    unittest.main()
