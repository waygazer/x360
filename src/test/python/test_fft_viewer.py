import sys
import time
import tkinter as tk
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fft_viewer import (
    FFTViewer, N, SIGNAL_SCALE, VIEW_SAMPLES, ReconstructionWindow,
    example_signal, reconstruct_components,
)


class FFTViewerTest(unittest.TestCase):
    def test_cpu_and_gpu_plots(self):
        root = tk.Tk()
        viewer = FFTViewer(root)
        try:
            root.update()
            for device in ("CPU", "GPU"):
                viewer.start(device)
                deadline = time.monotonic() + 30
                while viewer.future is not None and time.monotonic() < deadline:
                    root.update()
                    time.sleep(0.01)
                self.assertIsNone(viewer.future, "FFT timed out")
                self.assertIn(device, viewer.results, viewer.status.get())
                self.assertIn("match NumPy references", viewer.status.get())
                for kind in ("even", "odd", "combined"):
                    self.assertGreater(len(viewer.plots[(device, kind)].find_all()), 100)
                spectrum = np.abs(viewer.results[device].combined[:128])
                self.assertEqual(set(np.argsort(spectrum)[-3:]), {13, 37, 83})
                self.assertFalse(viewer.reconstruction_buttons[device].instate(["disabled"]))
                components, reconstructed = reconstruct_components(viewer.results[device].combined)
                x = np.arange(N)
                expected = {
                    13: 0.85 * np.sin(2 * np.pi * 13 * x / N),
                    37: 0.45 * np.sin(2 * np.pi * 37 * x / N),
                    83: 0.25 * np.cos(2 * np.pi * 83 * x / N),
                }
                for k, component in components.items():
                    np.testing.assert_allclose(component, expected[k], rtol=0, atol=1e-5)
                np.testing.assert_allclose(reconstructed, example_signal(), rtol=0, atol=1e-5)
                window = ReconstructionWindow(root, device, viewer.results[device].combined, viewer.signal)
                root.update()
                self.assertEqual(str(window.slider.cget("orient")), "horizontal")
                self.assertLess(window.canvases["original"].winfo_y(), window.slider.winfo_y())
                self.assertLess(window.slider.winfo_y(), window.canvases["sum"].winfo_y())
                for canvas in window.canvases.values():
                    self.assertGreater(len(canvas.find_all()), 4)
                for start in (0, 1000, N - VIEW_SAMPLES):
                    window.slider.set(start)
                    root.update()
                    self.assertEqual(window.start, start)
                    self.assertIn(f"Samples {start}–{start + VIEW_SAMPLES - 1}", window.range_info.get())
                    for key, canvas in window.canvases.items():
                        if key == "original":
                            tag, values = "original", viewer.signal
                        elif key == "sum":
                            tag, values = "reconstructed", reconstructed
                        else:
                            tag, values = "component", components[key]
                        coords = canvas.coords(tag)
                        self.assertEqual(len(coords), 2 * VIEW_SAMPLES)
                        height = canvas.winfo_height()
                        top, bottom = 8, height - 19
                        expected_y = (top + bottom) / 2 - float(values[start]) * (bottom - top) / (2 * SIGNAL_SCALE)
                        self.assertAlmostEqual(coords[1], expected_y)
                    original = window.canvases["original"]
                    summed = window.canvases["sum"]
                    self.assertEqual(original.winfo_width(), summed.winfo_width())
                    self.assertLessEqual(abs(original.winfo_height() - summed.winfo_height()), 1)
                    original_coords = np.array(original.coords("original")).reshape(-1, 2)
                    summed_coords = np.array(summed.coords("reconstructed")).reshape(-1, 2)
                    original_y = (original_coords[:, 1] - 8) / (original.winfo_height() - 27)
                    summed_y = (summed_coords[:, 1] - 8) / (summed.winfo_height() - 27)
                    np.testing.assert_allclose(original_y, summed_y, rtol=0, atol=1e-5)
                window.window.destroy()
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main()
