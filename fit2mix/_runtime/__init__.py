"""Lightweight cycle forecasting; NumPy inference does not import PyTorch."""

__all__ = ["CycleRouter"]


def __getattr__(name):
    if name == "CycleRouter":
        from .router import CycleRouter
        return CycleRouter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
