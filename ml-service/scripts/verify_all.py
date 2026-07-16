from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "ml-service"
PY = ML / ".venv" / "Scripts" / "python.exe"


def run(label: str, args: list[str], cwd: Path) -> bool:
    print(f"\n=== {label} ===")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ML)
    completed = subprocess.run(args, cwd=cwd, text=True, env=env)
    if completed.returncode == 0:
        print(f"[PASS] {label}")
        return True
    print(f"[FAIL] {label} exited {completed.returncode}")
    return False


def main() -> int:
    python = str(PY if PY.exists() else Path(sys.executable))
    checks = [
        ("pgvector", [python, "scripts/verify_pgvector.py"], ROOT),
        ("router", [python, "scripts/verify_router_agent.py"], ML),
        ("retrieval", [python, "scripts/verify_retrieval_agent.py"], ML),
        ("phase3 consolidated", [python, "scripts/verify_phase3b.py"], ML),
        ("eval harness", [python, "scripts/verify_eval_harness.py"], ML),
        ("phase5 scaffold", [python, "scripts/verify_phase5_scaffold.py"], ML),
    ]
    failures = [label for label, cmd, cwd in checks if not run(label, cmd, cwd)]
    if failures:
        print("\n[FAIL] Checks failed: " + ", ".join(failures))
        return 1
    print("\n[PASS] All available FinLens verification checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
