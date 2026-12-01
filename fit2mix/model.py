"""Portable public API for the frozen paper model."""
from pathlib import Path
import numpy as np

from ._runtime.final_v33 import FinalV33

WEIGHTS = Path(__file__).resolve().parent / "weights"


class Fit2Mix(FinalV33):
    """Frozen 2,430-parameter point forecaster (one instance per worker).

    ``history`` is a one-dimensional numeric series; NaN denotes missing data.
    ``seasonality`` is the period in observations, e.g. 24 for hourly daily data.
    The two banks use at most 3,072 and 16,384 observations respectively.
    """

    def __init__(self, weights_dir=None):
        directory = Path(weights_dir) if weights_dir is not None else WEIGHTS
        super().__init__(directory / "portfolio.json",
                         selection_json=directory / "final_model.json")

    @classmethod
    def from_portfolio(cls, portfolio_json):
        """Load a newly trained readout; this is not the frozen paper checkpoint."""
        from ._runtime.expert_portfolio_v18_numpy import NumpyExpertPortfolioV18
        from ._runtime.adaptive_portfolio_v18 import AdaptivePortfolioEvidence
        from ._runtime.robust_phase_v25 import RobustPhaseEvidenceV25
        from ._runtime.final_v33 import RUNTIME_FILES, _sha
        model = cls.__new__(cls)
        model.portfolio_json = Path(portfolio_json).resolve()
        model.portfolio = NumpyExpertPortfolioV18(model.portfolio_json)
        config = model.portfolio.experts[0].bank_config
        if any(e.bank_kind != "phase_evidence" or e.bank_config != config
               for e in model.portfolio.experts):
            raise ValueError("Expected shared phase-evidence bank configuration")
        model.original_bank = AdaptivePortfolioEvidence("pole_repair", **config)
        model.robust_bank = RobustPhaseEvidenceV25(**config)
        model.files_sha256 = {str(model.portfolio_json): _sha(model.portfolio_json)}
        for asset in model.portfolio.payload["experts"].values():
            model.files_sha256[str(model.portfolio_json.parent / asset["file"])] = asset["sha256"]
        runtime = Path(__file__).parent / "_runtime"
        model.runtime_sha256 = {name: _sha(runtime / name) for name in RUNTIME_FILES}
        model.last_details = {}
        model.variant = "custom_readout__robust16384_guard2"
        model.verify_assets()
        return model

    def predict_numpy(self, history, horizon, seasonality=1):
        result = super().predict_numpy(history, horizon, seasonality)
        self.last_details["variant"] = self.variant
        return result

    predict = predict_numpy

    def predict_channels(self, history, horizon, seasonality=1):
        """Forecast each column independently: [time, channels] -> [H, channels]."""
        values = np.asarray(history)
        if values.ndim != 2 or values.shape[1] < 1:
            raise ValueError("Expected a nonempty [time, channels] array")
        return np.stack([self.predict(values[:, c], horizon, seasonality)
                         for c in range(values.shape[1])], axis=1)
