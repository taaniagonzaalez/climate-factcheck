"""
Climate fact-checking pipeline, one module per stage.

This file runs before any other module of the package is imported, so it is the one safe
place to set PYTORCH_ENABLE_MPS_FALLBACK. Some operations are not supported on the Apple GPU
(the "mps" device); with this variable PyTorch runs them on the CPU instead of failing.
PyTorch reads the variable when it is imported, so it must be set before that happens.
"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
