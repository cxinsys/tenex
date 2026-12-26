# AOT CPU/CUDA extensions are installed here by setup.py.
# A missing or incompatible extension is an error, never implicit JIT recovery.

from pathlib import Path

TE_ONLY = Path(__file__).with_name("_te_only.py").is_file()
