# Bank Marketing Campaign Subscription Prediction

## Project Overview

This project uses machine learning to predict whether a bank customer will subscribe to a term deposit after a marketing campaign contact.

The target column is `y`:
- `yes` = the customer subscribed
- `no` = the customer did not subscribe

A **Logistic Regression** classification model is trained and evaluated using customer, campaign, and previous-contact information.

## Repository Contents

```text
Bank-Marketing-Campaign-Subscription-Prediction/
├── bank_marketing_prediction.py
├── bank.csv
├── README.md
├── requirements.txt
└── .gitignore
```

`bank.csv` is the dataset expected by the script. It is not included in this repository template; add your dataset locally after obtaining it from an appropriate source.

## Dataset

The code is written for the Bank Marketing dataset commonly distributed as `bank-full.csv` (45,211 records and 17 columns), with semicolon-separated values. If your downloaded file is named `bank-full.csv`, rename it to `bank.csv` or change `DATA_PATH` in the Python script.

The dataset contains customer and campaign attributes such as:

- `age`, `job`, `marital`, `education`
- `default`, `balance`, `housing`, `loan`
- `contact`, `day`, `month`
- `duration`, `campaign`, `pdays`, `previous`, `poutcome`
- `y` — the subscription outcome

## Tools and Libraries

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Joblib

## Project Workflow

### 1. Data Loading and Exploration
- Read the semicolon-separated CSV file using Pandas.
- Inspect the first records, dataset dimensions, data types, missing values, duplicate rows, and target distribution.

### 2. Data Cleaning
- Remove duplicate records.
- Remove rows without a target value.
- Handle missing numerical and categorical predictor values using median and most-frequent imputation within the preprocessing pipeline.

### 3. Target Encoding
The target is mapped to numeric values:
- `no` → `0`
- `yes` → `1`

### 4. Feature Preprocessing
- Numerical features are imputed using the median and standardized with `StandardScaler`.
- Categorical features are imputed using the most frequent value and converted with `OneHotEncoder`.
- `handle_unknown="ignore"` allows the model to process categories not seen during training.

### 5. Train-Test Split
The data is split into:
- 80% training data
- 20% testing data

Stratification preserves the target class proportions in both sets.

### 6. Model Training
A Logistic Regression classifier is trained. The preprocessing and model steps are combined in a Scikit-learn Pipeline so transformations are fitted on the training data only.

`class_weight="balanced"` is used to account for the unequal number of `yes` and `no` outcomes. The decision threshold and class weighting can affect precision and recall, so both should be considered when interpreting results.

### 7. Model Evaluation
The script reports:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Classification report
- Confusion matrix

It also saves a confusion matrix plot as `confusion_matrix.png`.

### 8. Save the Model
The fitted preprocessing and Logistic Regression pipeline is saved as:

`bank_marketing_logistic_regression.joblib`

## Important Modeling Note: `duration`

The original notebook included `duration` as an input feature. The supplied script excludes it by default because call duration is only known after the call. If the intended use is to decide whom to contact before a call, including duration would cause target leakage and would not be available at prediction time.

To reproduce a post-call model where call duration is known, set `INCLUDE_DURATION = True` in `bank_marketing_prediction.py`. Interpret results according to the intended prediction time.

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Bank-Marketing-Campaign-Subscription-Prediction.git
```

### 2. Open the project folder

```bash
cd Bank-Marketing-Campaign-Subscription-Prediction
```

### 3. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the dataset

Place the semicolon-separated dataset file named `bank.csv` in the project folder.

### 6. Run the script

```bash
python bank_marketing_prediction.py
```

The script prints evaluation metrics, displays and saves the confusion matrix, and saves the trained model pipeline.

## Results

The model's evaluation metrics are printed when the script runs. Results depend on the dataset version, feature choices, train-test split, and model settings. No fixed accuracy is claimed in advance.

For a marketing response problem, accuracy alone can be misleading because the `yes` class is less frequent. Review precision, recall, F1-score, ROC-AUC, and the confusion matrix together.

## Future Improvements

- Compare Logistic Regression with Decision Tree, Random Forest, and Gradient Boosting.
- Tune classification thresholds based on campaign goals.
- Use cross-validation and hyperparameter tuning.
- Analyze feature importance or model coefficients.
- Add precision-recall and ROC curves.
- Build a simple interface for entering customer details and viewing predictions.

## Author

**Your Name**

GitHub: https://github.com/YOUR-USERNAME

## Disclaimer

This is an educational machine learning project. Predictions should not be used as the sole basis for real customer targeting or financial decisions.
