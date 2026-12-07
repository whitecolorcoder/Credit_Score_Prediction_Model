import unittest

from pydantic import ValidationError

from src.app import CreditApplication, build_features, score


class CreditApiTests(unittest.TestCase):
    def test_scoring_accepts_missing_income_and_returns_model_metadata(self):
        application = CreditApplication.model_validate(
            {
                "age": 45,
                "DebtRatio": 0.32,
                "RevolvingUtilizationOfUnsecuredLines": 0.45,
                "NumberOfOpenCreditLinesAndLoans": 6,
                "NumberOfTime30-59DaysPastDueNotWorse": 0,
            }
        )

        features = build_features(application)
        response = score(application)

        self.assertEqual(features.shape, (1, 20))
        self.assertEqual(features.loc[0, "MonthlyIncome_missing"], 1)
        self.assertIn(response.decision_label, {"APPROVE", "MANUAL_REVIEW", "REJECT"})
        self.assertEqual(response.model_features, 20)
        self.assertEqual(len(response.top_model_features), 5)

    def test_negative_age_is_rejected(self):
        with self.assertRaises(ValidationError):
            CreditApplication(
                age=-1,
                DebtRatio=0.1,
                RevolvingUtilizationOfUnsecuredLines=0.1,
                NumberOfOpenCreditLinesAndLoans=1,
            )


if __name__ == "__main__":
    unittest.main()