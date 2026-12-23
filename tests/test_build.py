"""Configure the project without a build type and confirm it is still optimised."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent.parent
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.argv[1], "-S", str(root), "-B", tmp, "-DBUILD_TESTING=OFF", *sys.argv[2:]],
                   check=True, capture_output=True, text=True)
    cache = (Path(tmp) / "CMakeCache.txt").read_text(encoding="utf8", errors="replace")
    multi = "CMAKE_CONFIGURATION_TYPES:" in cache
    assert multi or "\nCMAKE_BUILD_TYPE:STRING=Release\n" in cache, "unoptimised by default"
print("default build is optimised")
