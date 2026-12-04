from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd


class LoanFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create date, income-to-loan, and log-income features from raw rows."""

    numeric_features = [
        "age",
        "income",
        "loan_amount",
        "credit_score",
        "employment_years",
        "application_year",
        "application_month",
        "income_to_loan_ratio",
        "log_income",
    ]
    categorical_features = ["city", "employment_type"]
    ordinal_feature = ["education"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy()
        dates = pd.to_datetime(frame["application_date"], errors="coerce")
        income = pd.to_numeric(frame["income"], errors="coerce")
        loan_amount = pd.to_numeric(frame["loan_amount"], errors="coerce")

        engineered = pd.DataFrame(index=frame.index)
        for column in [
            "age",
            "income",
            "loan_amount",
            "credit_score",
            "employment_years",
        ]:
            engineered[column] = pd.to_numeric(frame[column], errors="coerce")

        engineered["application_year"] = dates.dt.year
        engineered["application_month"] = dates.dt.month
        engineered["income_to_loan_ratio"] = income / loan_amount.replace(0, np.nan)
        engineered["log_income"] = np.log1p(income.clip(lower=0))
        for column in self.categorical_features + self.ordinal_feature:
            engineered[column] = frame[column]

        return engineered[
            self.numeric_features + self.categorical_features + self.ordinal_feature
        ]

