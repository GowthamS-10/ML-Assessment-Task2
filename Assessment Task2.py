from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from feature_engineering import LoanFeatureEngineer


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
OUTPUTS = ROOT / "outputs"
ARTIFACTS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)


def make_loan_data(n_samples=1500, random_state=42):
    rng = np.random.default_rng(random_state)
    age = rng.integers(21, 66, n_samples)
    income = rng.lognormal(mean=11.0, sigma=0.6, size=n_samples)
    loan_amount = rng.lognormal(mean=10.35, sigma=0.5, size=n_samples)
    credit_score = np.clip(rng.normal(680, 52, n_samples), 300, 850)
    employment_years = np.clip(
        age - 22 - rng.normal(7, 5, n_samples), 0, 40
    )
    city = rng.choice(["Chennai", "Mumbai", "Delhi", "Bengaluru"], n_samples)
    employment_type = rng.choice(
        ["Salaried", "Self-employed", "Contract"],
        n_samples,
        p=[0.62, 0.26, 0.12],
    )
    education = rng.choice(
        ["High School", "Bachelor", "Master", "Doctorate"],
        n_samples,
        p=[0.25, 0.42, 0.27, 0.06],
    )
    day_offsets = rng.integers(0, 365 * 6, n_samples)
    application_dates = (
        pd.Timestamp("2020-01-01") + pd.to_timedelta(day_offsets, unit="D")
    ).strftime("%Y-%m-%d")

    education_rank = pd.Series(education).map(
        {"High School": 0, "Bachelor": 1, "Master": 2, "Doctorate": 3}
    ).to_numpy()
    score = (
        0.010 * (credit_score - 650)
        + 0.8 * (np.log(income) - np.log(loan_amount))
        + 0.035 * employment_years
        + 0.25 * education_rank
        + 0.01 * (age - 40)
        + rng.normal(0, 0.30, n_samples)
    )
    approved = (score > 1.4).astype(int)

    raw = pd.DataFrame(
        {
            "age": age.astype(float),
            "income": income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "employment_years": employment_years,
            "city": city,
            "employment_type": employment_type,
            "education": education,
            "application_date": application_dates,
        }
    )
    for column, fraction in {
        "age": 0.04,
        "income": 0.06,
        "loan_amount": 0.04,
        "credit_score": 0.05,
        "employment_years": 0.04,
        "city": 0.04,
        "employment_type": 0.03,
        "education": 0.03,
        "application_date": 0.02,
    }.items():
        missing_rows = rng.choice(n_samples, size=int(n_samples * fraction), replace=False)
        raw.loc[missing_rows, column] = np.nan

    return raw, approved


def build_pipeline(numeric_imputer="median"):
    engineer = LoanFeatureEngineer()
    numeric_features = engineer.numeric_features
    categorical_features = engineer.categorical_features
    ordinal_feature = engineer.ordinal_feature

    if numeric_imputer == "median":
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    elif numeric_imputer == "knn":
        numeric_pipeline = Pipeline(
            [
                ("scale_for_knn", StandardScaler()),
                ("imputer", KNNImputer(n_neighbors=5)),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        raise ValueError("numeric_imputer must be 'median' or 'knn'")

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    ordinal_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[["High School", "Bachelor", "Master", "Doctorate"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
            ("ordered", ordinal_pipeline, ordinal_feature),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("feature_engineering", engineer),
            ("preprocessing", preprocess),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


X, y = make_loan_data()
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = []
for imputer in ["median", "knn"]:
    candidate = build_pipeline(numeric_imputer=imputer)
    scores = cross_val_score(
        candidate,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    cv_results.append(
        {
            "numeric_imputer": imputer,
            "cv_accuracy_mean": scores.mean(),
            "cv_accuracy_std": scores.std(),
        }
    )
    print(
        f"{imputer} imputer CV accuracy: "
        f"{scores.mean():.4f} +/- {scores.std():.4f}"
    )

cv_table = pd.DataFrame(cv_results)
cv_table.to_csv(OUTPUTS / "assessment_task2_cv_comparison.csv", index=False)
best_imputer = cv_table.loc[cv_table["cv_accuracy_mean"].idxmax(), "numeric_imputer"]
print(f"\nSelected numeric imputer: {best_imputer}")
print(f"Pipeline CV accuracy: {cv_table['cv_accuracy_mean'].max():.4f}")

fitted_pipeline = build_pipeline(numeric_imputer=best_imputer)
fitted_pipeline.fit(X_train, y_train)
test_accuracy = accuracy_score(y_test, fitted_pipeline.predict(X_test))
print(f"Held-out test accuracy: {test_accuracy:.4f}")

model_path = ARTIFACTS / "loan_approval_pipeline.joblib"
joblib.dump(fitted_pipeline, model_path)

new_raw_rows = pd.DataFrame(
    [
        {
            "age": 32,
            "income": 92000,
            "loan_amount": 24000,
            "credit_score": 735,
            "employment_years": 8,
            "city": "Chennai",
            "employment_type": "Salaried",
            "education": "Bachelor",
            "application_date": "2025-03-15",
        },
        {
            "age": 46,
            "income": 68000,
            "loan_amount": 51000,
            "credit_score": 625,
            "employment_years": 14,
            "city": "Mumbai",
            "employment_type": "Self-employed",
            "education": "Master",
            "application_date": "2025-07-02",
        },
        {
            "age": 29,
            "income": 54000,
            "loan_amount": 30000,
            "credit_score": 690,
            "employment_years": 5,
            "city": "Delhi",
            "employment_type": "Contract",
            "education": "High School",
            "application_date": "2025-11-20",
        },
    ]
)
loaded_pipeline = joblib.load(model_path)
new_predictions = loaded_pipeline.predict(new_raw_rows)
print("\nPredictions for 3 new raw rows:", new_predictions.tolist())
print("Saved fitted pipeline:", model_path)

