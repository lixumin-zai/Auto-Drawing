"""Img2Draw: Decoupled VLM + 3D Continuous Pen-Tip Flow Matching for Full-Image Writing Trajectory Recovery."""
import os

# Prevent transformers 5.x from attempting hub kernel network lookups on offline GPU nodes
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

__version__ = "0.1.0"
