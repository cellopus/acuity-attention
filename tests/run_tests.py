"""Run the whole CPU test suite — the target behind ``make test``.

Discovers every ``tests/test_*.py``, runs each in its own process (forced onto
CPU, so the suite never touches a GPU and processes stay isolated — e.g. the
checkpoint test points ``acuity.checkpoint.MODEL_DIR`` at a temporary
directory), and aggregates the results. Exits non-zero if any file fails; a
file that SKIPs (an optional dependency missing) does not fail the run.

    uv run python tests/run_tests.py        # or: make test
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    files = sorted(glob.glob(os.path.join(_HERE, "test_*.py")))
    if not files:
        print("no tests found")
        return 1
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")   # CPU-only, deterministic
    failed = []
    print(f"running {len(files)} test file(s) on CPU\n")
    for f in files:
        name = os.path.basename(f)
        r = subprocess.run([sys.executable, f], env=env, capture_output=True, text=True)
        summary = next((ln for ln in reversed(r.stdout.splitlines()) if ln.strip()), "")
        status = "ok " if r.returncode == 0 else "FAIL"
        print(f"  [{status}] {name:32s} {summary.strip()}")
        if r.returncode != 0:
            failed.append(name)
            # surface the failing detail
            for ln in r.stdout.splitlines():
                if "FAIL" in ln:
                    print(f"          {ln.strip()}")
            if r.stderr.strip():
                print(f"          stderr: {r.stderr.strip().splitlines()[-1]}")
    print()
    if failed:
        print(f"FAILED: {len(failed)}/{len(files)} file(s): {', '.join(failed)}")
        return 1
    print(f"all {len(files)} test file(s) passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
