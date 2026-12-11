"""Install requirements into the Python that runs this file (your .venv).
Handy from VS Code's Run button:  python scripts/install_deps.py"""
import subprocess, sys
from pathlib import Path
req = Path(__file__).resolve().parent.parent / "requirements.txt"
print(f"Installing {req} with {sys.executable}\n", flush=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(req)])
print("\nDone. Now run: python main.py")
