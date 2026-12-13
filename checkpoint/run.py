"""Reproduce the fixed checkpoint and both development diagnostics."""
from pathlib import Path
import subprocess
import sys

for stage in ('baseline.py', 'diagnose.py', 'transfer.py'):
    subprocess.run([sys.executable, str(Path(__file__).resolve().with_name(stage)), *sys.argv[1:]], check=True)

subprocess.run([sys.executable, str(Path(__file__).resolve().with_name('check_transfer.py')), *sys.argv[1:]], check=True)
