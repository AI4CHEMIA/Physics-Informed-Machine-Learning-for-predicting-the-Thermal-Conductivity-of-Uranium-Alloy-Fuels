"""Imported first by every pipeline script: repository root as working directory, src/ on the import path.
Keeps the library modules importable under their plain names (features, models, pinn, ...), which the stored
model pickles in results/ refer to."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
os.chdir(ROOT)
