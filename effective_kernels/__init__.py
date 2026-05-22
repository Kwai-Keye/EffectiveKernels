"""
EffectiveKernels - High-performance kernel library
"""

__version__ = "0.1.0"

from . import _C, ops

__all__ = ["ops", "_C", "__version__"]