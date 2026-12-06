"""Replication package for Rao et al. (IEEE Access, 2021)."""

from __future__ import annotations

import os

# Avoid non-writable default ~/.config/matplotlib warning in restricted environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

__all__ = ["__version__"]
__version__ = "0.1.0"
