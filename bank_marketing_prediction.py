"""
Bank Marketing Campaign Subscription Prediction
------------------------------------------------
Train a Logistic Regression model to predict whether a customer subscribes
to a term deposit (target: y = yes/no).

Expected dataset:
    bank.csv

The CSV should use semicolon (;) as its delimiter, as in the Bank Marketing
"bank-full" dataset. Place it in the same directory as this script.

Note:
    The "duration" feature is excluded by default because call duration is
    only known after a phone call has taken place. Including it can create
    target leakage if the model is intended to support decisions before a call.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# -----------------------------
# 1. Configuration
# -----------------------------
DATA_PATH = Path("bank.csv")
MODEL_PATH = Path("bank_marketing_logistic_regression.joblib")
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Keep False for realistic prediction before a call.
# Set True only when predicting after a call and duration is available.
INCLUDE_DURATION = False


# -----------------------------
# 2. Load and explore the data
# -----------------------------
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_PATH.resolve()}. "
        "Place bank.csv in the project directory."
    )

df = pd.read_csv(DATA_PATH, sep=";")

print("\n--- Dataset preview ---")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nTarget distribution:\n", df["y"].value_counts())


# -----------------------------
# 3. Clean and prepare the data
# -----------------------------
df = df.drop_duplicates().copy()
df = df.dropna(subset=["y"]).copy()

# Remove rows with missing target labels; predictors are imputed in the pipeline.
X = df.drop(columns=["y"]).copy()
y = df["y"].astype(str).str.strip().str.lower()

# The target should contain the expected two classes.
valid_target_values = {"yes", "no"}
unexpected_values = set(y.unique()) - valid_target_values
if unexpected_values:
    raise ValueError(f"Unexpected target values in y: {unexpected_values}")

# Convert target labels to numeric values: no=0, yes=1.
y = y.map({"no": 0, "yes": 1})

# Exclude duration by default to avoid using information only available
# after the marketing call has finished.
if not INCLUDE_DURATION and "duration" in X.columns:
    X = X.drop(columns=["duration"])

# Separate categorical and numerical predictor columns.
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()

print("\nNumerical features:", numeric_features)
print("\nCategorical features:", categorical_features)


# -----------------------------
# 4. Preprocessing pipelines
# -----------------------------
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ],
    remainder="drop",
)


# -----------------------------
# 5. Split the data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))


# -----------------------------
# 6. Build and train the model
# -----------------------------
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

model.fit(X_train, y_train)


# -----------------------------
# 7. Make predictions
# -----------------------------
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]


# -----------------------------
# 8. Evaluate the model
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

print("\n--- Model evaluation ---")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print("\nClassification report:\n")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No subscription", "Subscription"],
        zero_division=0,
    )
)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
print("Confusion matrix:\n", cm)


# -----------------------------
# 9. Visualize the confusion matrix
# -----------------------------
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No", "Yes"],
).plot(cmap="Blues", values_format="d")

plt.title("Bank Marketing - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()


# -----------------------------
# 10. Save the trained pipeline
# -----------------------------
joblib.dump(model, MODEL_PATH)
print(f"\nTrained model saved to: {MODEL_PATH}")


# -----------------------------
# 11. Example prediction
# -----------------------------
# Example: use one row from the test set to demonstrate prediction.
sample_customer = X_test.iloc[[0]]
sample_prediction = model.predict(sample_customer)[0]
sample_probability = model.predict_proba(sample_customer)[0, 1]

print("\n--- Example customer prediction ---")
print("Predicted result:", "Yes - likely to subscribe" if sample_prediction == 1
      else "No - unlikely to subscribe")
print(f"Predicted subscription probability: {sample_probability:.2%}")
