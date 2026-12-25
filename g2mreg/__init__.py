"""G2M-Reg training-free registration."""
from .core.factory import build_matcher
from .core.registration import G2MReg

__all__ = ["G2MReg", "build_matcher"]
