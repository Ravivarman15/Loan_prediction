
import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
N_ROWS = 1200
DATASET_PATH = "dataset.csv"
MODEL_PATH = "model.pkl"

# Categorical columns that need label encoding
CATEGORICAL_COLS = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]
NUMERIC_COLS = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]
TARGET_COL = "Loan_Status"


# ---------------------------------------------------------------------------
# 1. Synthetic dataset generation
# ---------------------------------------------------------------------------
def generate_dataset(n_rows: int = N_ROWS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a realistic synthetic loan-prediction dataset."""
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], size=n_rows, p=[0.78, 0.22])
    married = rng.choice(["Yes", "No"], size=n_rows, p=[0.65, 0.35])
    dependents = rng.choice(["0", "1", "2", "3+"], size=n_rows, p=[0.55, 0.20, 0.17, 0.08])
    education = rng.choice(["Graduate", "Not Graduate"], size=n_rows, p=[0.78, 0.22])
    self_employed = rng.choice(["Yes", "No"], size=n_rows, p=[0.15, 0.85])
    property_area = rng.choice(["Urban", "Semiurban", "Rural"], size=n_rows, p=[0.35, 0.40, 0.25])

    applicant_income = rng.normal(loc=5400, scale=2800, size=n_rows).clip(1500, 25000).astype(int)
    has_coapplicant = rng.random(n_rows) < 0.55
    coapplicant_income = np.where(
        has_coapplicant,
        rng.normal(loc=2100, scale=1500, size=n_rows).clip(0, 15000),
        0,
    ).astype(int)

    loan_amount = (rng.normal(loc=145, scale=70, size=n_rows).clip(20, 700)).astype(int)
    loan_amount_term = rng.choice(
        [60, 120, 180, 240, 300, 360, 480],
        size=n_rows,
        p=[0.02, 0.05, 0.10, 0.12, 0.10, 0.55, 0.06],
    )
    credit_history = rng.choice([1.0, 0.0], size=n_rows, p=[0.84, 0.16])

    # Build a probability of loan approval driven by realistic factors
    total_income = applicant_income + coapplicant_income
    emi_proxy = loan_amount * 1000 / np.maximum(loan_amount_term, 1)
    affordability = total_income / np.maximum(emi_proxy, 1)

    score = (
        0.55 * credit_history
        + 0.18 * (affordability > 1.5).astype(float)
        + 0.10 * (education == "Graduate").astype(float)
        + 0.07 * (married == "Yes").astype(float)
        + 0.06 * (property_area == "Semiurban").astype(float)
        + 0.04 * (self_employed == "No").astype(float)
    )
    score += rng.normal(0, 0.08, size=n_rows)  # noise
    approve_prob = 1 / (1 + np.exp(-(score - 0.55) * 6))
    loan_status = np.where(rng.random(n_rows) < approve_prob, "Y", "N")

    df = pd.DataFrame(
        {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_amount_term,
            "Credit_History": credit_history,
            "Property_Area": property_area,
            "Loan_Status": loan_status,
        }
    )

    # Inject a few missing values to simulate real-world data
    for col, frac in [("LoanAmount", 0.02), ("Credit_History", 0.03), ("Self_Employed", 0.02)]:
        mask = rng.random(n_rows) < frac
        df.loc[mask, col] = np.nan

    return df


# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame):
    """Impute missing values and label-encode all categorical columns.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target (1 = approved, 0 = rejected).
    encoders : dict
        Fitted LabelEncoders keyed by column name (needed at inference time).
    """
    df = df.copy()

    # Impute missing values
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna(df[col].mode()[0])
    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())

    # Encode categoricals
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # Encode target separately so we always know that 'Y' -> 1
    df[TARGET_COL] = df[TARGET_COL].map({"Y": 1, "N": 0}).astype(int)

    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS
    X = df[feature_cols]
    y = df[TARGET_COL]
    return X, y, encoders, feature_cols


# ---------------------------------------------------------------------------
# 3. Training pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    print(">>> Generating synthetic dataset...")
    df = generate_dataset()
    df.to_csv(DATASET_PATH, index=False)
    print(f"    Saved {len(df)} rows to {DATASET_PATH}")

    print(">>> Preprocessing...")
    X, y, encoders, feature_cols = preprocess(df)

    print(">>> Train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print(">>> Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n    Test accuracy : {accuracy:.4f}")
    print("\n    Classification report:")
    print(classification_report(y_test, y_pred, target_names=["Rejected", "Approved"]))

    # Feature importance for the dashboard
    feature_importance = dict(
        sorted(
            zip(feature_cols, model.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    # Persist everything the Streamlit app needs in a single artefact
    artefact = {
        "model": model,
        "encoders": encoders,
        "feature_cols": feature_cols,
        "accuracy": float(accuracy),
        "feature_importance": feature_importance,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artefact, f)
    print(f"\n>>> Saved trained pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    # Keep relative paths working no matter where the script is launched from
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
