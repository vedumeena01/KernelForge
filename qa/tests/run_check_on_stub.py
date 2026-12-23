"""TEST ONLY: run qa/check.py against the stub. Never an integration pass."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check  # noqa: E402

if __name__ == "__main__":
    accept = "--reject-fixtures" not in sys.argv
    args = [a for a in sys.argv[1:] if a != "--reject-fixtures"]
    sys.exit(check.main(["--exe", "TEST-ONLY-STUB", *args],
                        _launcher=[sys.executable, str(HERE / "stub_kf_bench.py")], _allow_fixture=accept))
