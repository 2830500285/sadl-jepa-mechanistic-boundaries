"""Master script to reproduce all 9 main paper experiments (Exp 1-9) on CPU (~65s)."""
import subprocess
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "run_four_cpu_experiments.py",
    "run_remaining_cpu_experiments.py",
    "run_platonic_tangent_slots.py",
]

for script in SCRIPTS:
    print(f"\n{'=' * 72}\nRunning {script}...\n{'=' * 72}")
    subprocess.run([sys.executable, str(EXP_DIR / script)], check=True)

print("\nAll 9 main paper experiments completed! Updated figures saved in figures/.")
