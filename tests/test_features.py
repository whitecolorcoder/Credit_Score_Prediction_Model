import unittest

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, engineer_features


class EngineerFeaturesTests(unittest.TestCase):
    def test_feature_contract_and_expected_values(self):
        raw = pd.DataFrame(
            [
                {
                    "RevolvingUtilizationOfUnsecuredLines": 0.45,
                    "age": 45,
                    "NumberOfTime30-59DaysPastDueNotWorse": 1,
                    "DebtRatio": 0.32,
                    "MonthlyIncome": 5400,
                    "NumberOfOpenCreditLinesAndLoans": 6,
                    "NumberOfTimes90DaysLate": 0,
                    "NumberRealEstateLoansOrLines": 1,
                    "NumberOfTime60-89DaysPastDueNotWorse": 2,
                    "NumberOfDependents": 2,
                }
            ]
        )

        features = engineer_features(raw)

        self.assertEqual(list(features.columns), FEATURE_COLUMNS)
        self.assertEqual(len(FEATURE_COLUMNS), 20)
        self.assertEqual(features.loc[0, "num_delinquencies"], 3)
        self.assertEqual(features.loc[0, "age_risk"], 2)
        self.assertAlmostEqual(features.loc[0, "MonthlyIncome_log"], np.log1p(5400))

    def test_missing_values_are_flagged_before_imputation(self):
        raw = pd.DataFrame(
            [
                {
                    "RevolvingUtilizationOfUnsecuredLines": 0.2,
                    "age": 40,
                    "DebtRatio": 0.5,
                    "MonthlyIncome": np.nan,
                    "NumberOfOpenCreditLinesAndLoans": 4,
                    "NumberOfDependents": np.nan,
                }
            ]
        )

        features = engineer_features(raw)

        self.assertEqual(features.loc[0, "MonthlyIncome_missing"], 1)
        self.assertEqual(features.loc[0, "NumberOfDependents_missing"], 1)
        self.assertTrue(np.isnan(features.loc[0, "MonthlyIncome_log"]))


if __name__ == "__main__":
    unittest.main()