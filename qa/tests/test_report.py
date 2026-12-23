"""TEST ONLY. The report script must refuse what the validator refuses."""
import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "scripts"), str(HERE.parent), str(HERE)]
import make_report  # noqa: E402
import verify_results as vr  # noqa: E402
from test_verify_results import Folder, skipped  # noqa: E402


class Report(unittest.TestCase):
    def go(self, folder, fixture=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run, self.out = Path(tmp.name) / "run", Path(tmp.name) / "report"
        run.mkdir()
        folder.write(run)
        old, vr.ALLOW_FIXTURE_DEFAULT = vr.ALLOW_FIXTURE_DEFAULT, fixture
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return make_report.main(["--run", str(run), "--out", str(self.out)])
        finally:
            vr.ALLOW_FIXTURE_DEFAULT = old

    def test_fixture_and_bad_data_produce_nothing(self):
        self.assertEqual(self.go(Folder(), fixture=False), 1)
        self.assertFalse(self.out.exists())
        bad = Folder()
        bad.rows[0]["median_ms"] = 0.1
        self.assertEqual(self.go(bad), 1)
        self.assertFalse(self.out.exists())

    def test_content(self):
        self.assertEqual(self.go(Folder()), 0)
        text = (self.out / "report.md").read_text(encoding="utf-8")
        for part in ("TEST ONLY", "2.250x of naive", "0.600x of naive", "Slower than", "| skipped |"):
            self.assertIn(part, text)
        plots = len(list(self.out.glob("*.png")))
        self.assertEqual(plots, 2 if importlib.util.find_spec("matplotlib") else 0)

    def test_skipped_only_run_has_no_plot(self):
        f = Folder()
        f.rows, f.samples = [skipped()], {"fixture": True}
        self.assertEqual(self.go(f), 3)
        self.assertEqual(list(self.out.glob("*.png")), [])


if __name__ == "__main__":
    unittest.main()
