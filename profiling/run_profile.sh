#!/usr/bin/env bash
# Linux launcher. Every argument goes to kf_profile.py; see --help there.
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for python in "${PYTHON:-}" python3 python; do
  [ -n "$python" ] || continue
  if "$python" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
    exec "$python" "$here/kf_profile.py" "$@"
  fi
done
echo "Python 3.10 or newer was not found. Set PYTHON to its path." >&2
exit 2
