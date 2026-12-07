import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

FEATURE_COLUMNS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "DebtRatio",
    "MonthlyIncome_log",
    "MonthlyIncome_missing",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents",
    "NumberOfDependents_missing",
    "num_delinquencies",
    "severe_delinquency",
    "high_debt_ratio",
    "util_x_open_accounts",
    "delinq_per_account",
    "debt_to_income",
    "credit_per_account",
    "age_risk",
]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build the model's ordered feature matrix from raw application fields."""
    frame = data.copy()
    for column in RAW_COLUMNS:
        if column not in frame:
            frame[column] = np.nan

    frame["RevolvingUtilizationOfUnsecuredLines"] = frame[
        "RevolvingUtilizationOfUnsecuredLines"
    ].clip(upper=10)

    income = pd.to_numeric(frame["MonthlyIncome"], errors="coerce").clip(lower=0)
    frame["MonthlyIncome_log"] = np.log1p(income)
    frame["MonthlyIncome_missing"] = frame["MonthlyIncome"].isna().astype(int)
    frame["NumberOfDependents_missing"] = frame["NumberOfDependents"].isna().astype(int)

    delinquency_columns = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
    ]
    frame["num_delinquencies"] = frame[delinquency_columns].fillna(0).sum(axis=1)
    frame["severe_delinquency"] = (frame["NumberOfTimes90DaysLate"] > 0).astype(int)
    frame["high_debt_ratio"] = (frame["DebtRatio"] > 1).astype(int)

    open_accounts = frame["NumberOfOpenCreditLinesAndLoans"]
    frame["util_x_open_accounts"] = (
        frame["RevolvingUtilizationOfUnsecuredLines"] * open_accounts.fillna(0)
    )
    frame["delinq_per_account"] = frame["num_delinquencies"] / open_accounts.replace(
        0, 1
    ).fillna(1)
    frame["debt_to_income"] = frame["DebtRatio"] / (income + 1)
    frame["credit_per_account"] = income / (open_accounts + 1)
    frame["age_risk"] = pd.cut(
        frame["age"], bins=[0, 25, 35, 50, 65, 100], labels=False
    )

    return frame[FEATURE_COLUMNS].astype(float)