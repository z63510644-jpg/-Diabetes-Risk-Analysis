import unittest
import pandas as pd
from ml_model import FEATURES, TARGET, load_dataset, risk_band, recommendations

class DiabetesMLTests(unittest.TestCase):
    def test_feature_contract(self):
        self.assertEqual(len(FEATURES), 8)
        self.assertEqual(TARGET, "Outcome")
    def test_risk_bands(self):
        self.assertEqual(risk_band(0.0)[0], "low")
        self.assertEqual(risk_band(0.2999)[0], "low")
        self.assertEqual(risk_band(0.30)[0], "moderate")
        self.assertEqual(risk_band(0.5999)[0], "moderate")
        self.assertEqual(risk_band(0.60)[0], "high")
        self.assertEqual(risk_band(1.0)[0], "high")
    def test_recommendations_bilingual(self):
        for lang in ("en","ar"):
            for band in ("low","moderate","high"):
                self.assertGreaterEqual(len(recommendations(band,lang)),3)
    def test_dataset_and_missing_zero_values(self):
        frame=load_dataset()
        self.assertEqual(len(frame),768)
        self.assertTrue(set(FEATURES+[TARGET]).issubset(frame.columns))
        self.assertTrue(pd.isna(frame.loc[0,"Insulin"]))

if __name__=="__main__":
    unittest.main(verbosity=2)
