import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from fit2mix import Fit2Mix
from fit2mix.model import WEIGHTS


class ReleaseTests(unittest.TestCase):
    def test_original_forecasts(self):
        model = Fit2Mix()
        with np.load(Path(__file__).with_name("reference_forecasts.npz"), allow_pickle=False) as fixture:
            for i, case in enumerate(json.loads(str(fixture["metadata"]))):
                with self.subTest(case=case["name"]):
                    x = fixture[f"x{i}"]
                    before = x.copy()
                    point = model.predict(x, case["horizon"], case["seasonality"])
                    # BLAS/platform differences can change the last few bits.
                    np.testing.assert_allclose(point, fixture[f"y{i}"], rtol=2e-5, atol=2e-5)
                    np.testing.assert_array_equal(x, before)
                    self.assertEqual(point.dtype, np.float32)
                    self.assertEqual(model.last_details["loaded_global_parameters"], 2430)

    def test_numpy_only_import(self):
        subprocess.run([sys.executable, "-c",
                        "import sys; from fit2mix import Fit2Mix; Fit2Mix(); assert 'torch' not in sys.modules"], check=True)

    def test_invalid_requests(self):
        model = Fit2Mix()
        for x, h, p in [([1, 2], 0, 1), ([1, 2], True, 1), ([1, 2], 2, 0),
                        ([[1, 2]], 2, 1), ([1 + 2j], 2, 1)]:
            with self.subTest(x=x, h=h, p=p), self.assertRaises(ValueError):
                model.predict(x, h, p)

    def test_tampered_weights_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "weights"
            shutil.copytree(WEIGHTS, folder)
            path = folder / "expert_short/model.json"
            path.write_text(path.read_text() + " ")
            with self.assertRaises(ValueError):
                Fit2Mix(folder)

    def test_channels(self):
        model = Fit2Mix()
        x = np.stack([np.arange(48), np.full(48, 3.)], axis=1)
        prediction = model.predict_channels(x, 12, 24)
        self.assertEqual(prediction.shape, (12, 2))
        np.testing.assert_array_equal(prediction[:, 0], model.predict(x[:, 0], 12, 24))
        np.testing.assert_array_equal(prediction[:, 1], model.predict(x[:, 1], 12, 24))

    def test_reference_summary(self):
        from fit2mix.summarize import summarize
        root = Path(__file__).resolve().parents[1] / "reference"
        score = summarize(root / "gift_point_results.csv", "gift", root / "seasonal_naive.csv")
        self.assertAlmostEqual(score["normalized_MASE"], .7717825317519317, places=12)
        self.assertAlmostEqual(score["normalized_MAE"], .7594992512072742, places=12)
        self.assertAlmostEqual(score["normalized_MSE"], .5847578269570127, places=12)


if __name__ == "__main__":
    unittest.main()
