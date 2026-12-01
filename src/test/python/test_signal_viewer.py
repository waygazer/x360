import sys
import time
import tkinter as tk
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from signal_viewer import SignalViewer


class SignalViewerTest(unittest.TestCase):
    def test_compute_and_plot_both_devices(self):
        root = tk.Tk()
        viewer = SignalViewer(root, duration_seconds=1.0)
        try:
            root.update()
            for name in ("CPU", "GPU"):
                viewer.start(name)
                deadline = time.monotonic() + 30
                while viewer.future is not None and time.monotonic() < deadline:
                    root.update()
                    time.sleep(0.01)
                self.assertIsNone(viewer.future, "computation timed out")
                self.assertIn(name, viewer.results, viewer.status.get())
                self.assertIn("Time (individual):", viewer.time_text[name].get())
                self.assertGreater(len(viewer.canvases[name].find_all()), 8)
            self.assertIn("Outputs match", viewer.status.get())
            viewer.start("Both")
            deadline = time.monotonic() + 30
            while viewer.future is not None and time.monotonic() < deadline:
                root.update()
                time.sleep(0.01)
            self.assertIsNone(viewer.future, "concurrent computation timed out")
            self.assertIn("Outputs match", viewer.status.get())
            self.assertIn("CPU/GPU call overlap", viewer.status.get())
            self.assertIsNotNone(viewer.last_overlap_ms)
            self.assertGreater(viewer.last_overlap_ms, 0)
            for name in ("CPU", "GPU"):
                self.assertIn("Time (simultaneous):", viewer.time_text[name].get())
            viewer.start("Timed")
            deadline = time.monotonic() + 30
            while viewer.future is not None and time.monotonic() < deadline:
                root.update()
                time.sleep(0.01)
            self.assertIsNone(viewer.future, "timed comparison timed out")
            self.assertIn("Outputs match", viewer.status.get())
            self.assertIn("GPU/CPU =", viewer.status.get())
            for name in ("CPU", "GPU"):
                self.assertGreater(viewer.batch_counts[name], 0)
                self.assertIn(f"{viewer.batch_counts[name]:,} batches", viewer.progress_text[name].get())
                self.assertIn("Time per batch:", viewer.time_text[name].get())
                self.assertIn("average", viewer.time_text[name].get())
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main()
