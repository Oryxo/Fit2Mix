"""Lightweight cycle forecasting; NumPy inference does not import PyTorch."""

__all__ = ["ForecastDetails", "TinyCycleFM", "CycleRouter"]


def __getattr__(name):
    if name in ("ForecastDetails", "TinyCycleFM"):
        from . import model
        return getattr(model, name)
    if name == "CycleRouter":
        from .router import CycleRouter
        return CycleRouter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
