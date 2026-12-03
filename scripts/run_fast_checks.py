"""Run fast verification checks: config validation + fast pytest tier."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mmwave_har.config import load_config  # noqa: E402


def main() -> int:
    cfg_path = REPO_ROOT / "configs" / "default.yaml"
    cfg = load_config(cfg_path)
    print(f"[fast-check] Loaded config: {cfg_path} (seed={cfg['experiment']['seed']}, dataset={cfg['dataset']['name']})")

    cmd = [sys.executable, "-m", "pytest", "tests/fast", "-m", "fast", "-v"]
    print(f"[fast-check] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if proc.returncode == 0:
        print("[fast-check] PASS")
    else:
        print(f"[fast-check] FAIL (exit code {proc.returncode})")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
