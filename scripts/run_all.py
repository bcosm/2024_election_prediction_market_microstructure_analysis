"""Run the full pipeline: python scripts/run_all.py [--fetch]"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["s00_reproduce.py", "s01_prepare.py", "s02_impact.py", "s03_events.py", "s04_granger.py", "s05_figures.py", "s07_threshold_robustness.py", "s06_numbers.py"]

if __name__ == "__main__":
    if "--fetch" in sys.argv or not (ROOT / "raw" / "PRES-2024-KH.jsonl.gz").exists():
        subprocess.run([sys.executable, str(ROOT / "pipeline" / "fetch_trades.py"),
                        "--out", str(ROOT / "raw")], check=True)
    subprocess.run([sys.executable, str(ROOT / "pipeline" / "verify_raw.py")], check=True)
    for s in STAGES:
        print(f"=== {s}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / s)], check=True)