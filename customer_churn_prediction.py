# ============================================================
# HANDS-ON PROJECT 2 — CUSTOMER CHURN PREDICTION
# WITHOUT CSV FILE
# ============================================================

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# 2. CREATE CUSTOMER CHURN DATASET
# ============================================================

# We are creating the dataset directly in Python.
# No CSV file is required.

np.random.seed(42)

n_customers = 500

# Create customer information
tenure = np.random.randint(
    1,
    73,
    n_customers
)

monthly_charges = np.round(
    np.random.uniform(
        30,
        120,
        n_customers
    ),
    2
)

complaints = np.random.randint(
    0,
    6,
    n_customers
)

contract = np.random.choice(
    [
        "Month-to-month",
        "One year",
        "Two year"
    ],
    n_customers,
    p=[
        0.55,
        0.25,
        0.20
    ]
)


# ============================================================
# 3. CREATE REALISTIC CHURN TARGET
# ============================================================

# Create a churn probability.
#
# Higher churn probability:
# - Short tenure
# - High monthly charges
# - More complaints
# - Month-to-month contract
#
# Lower churn probability:
# - Long tenure
# - One-year contract
# - Two-year contract

churn_score = (
    0.04
    - 0.025 * tenure
    + 0.018 * (monthly_charges - 70)
    + 0.55 * complaints
    + np.where(
        contract == "Month-to-month",
        1.8,
        0
    )
    + np.where(
        contract == "One year",
        -0.8,
        0
    )
    + np.where(
        contract == "Two year",
        -1.5,
        0
    )
)

# Convert score to probability
churn_probability = 1 / (
    1 + np.exp(-churn_score)
)

# Generate 0 or 1 based on probability
churn = np.random.binomial(
    1,
    churn_probability
)


# ============================================================
# 4. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame({

    "tenure": tenure,

    "MonthlyCharges": monthly_charges,

    "Complaints": complaints,

    "Contract": contract,

    "Churn": churn

})


# ============================================================
# 5. DISPLAY DATASET
# ============================================================

print("=" * 60)
print("CUSTOMER CHURN DATASET")
print("=" * 60)

print(
    df.head(10)
)

print("\nDataset Shape:")
print(
    df.shape
)

print("\nColumn Names:")
print(
    df.columns.tolist()
)

print("\nChurn Distribution:")
print(
    df["Churn"].value_counts()
)


# ============================================================
# 6. ENCODE CONTRACT COLUMN
# ============================================================

df_encoded = pd.get_dummies(
    df,
    columns=["Contract"],
    drop_first=True
)


print("\nEncoded Dataset:")
print(
    df_encoded.head()
)


# ============================================================
# 7. SEPARATE FEATURES AND TARGET
# ============================================================

X = df_encoded.drop(
    columns=["Churn"]
)

y = df_encoded["Churn"]


# ============================================================
# 8. TRAIN-TEST SPLIT
# ============================================================

# stratify=y ensures that the churn ratio is maintained
# in both training and testing datasets.

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print("\n" + "=" * 60)
print("TRAIN-TEST SPLIT")
print("=" * 60)

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# ============================================================
# 9. CREATE MODEL PIPELINE
# ============================================================

# StandardScaler:
# Scales numerical features.
#
# LogisticRegression:
# Classification algorithm.
#
# Pipeline:
# Prevents data leakage.

model = make_pipeline(

    StandardScaler(),

    LogisticRegression(
        max_iter=1000
    )

)


# ============================================================
# 10. TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)


print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED")
print("=" * 60)


# ============================================================
# 11. MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(
    X_test
)


# ============================================================
# 12. CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


# ============================================================
# 13. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(
    f"Accuracy : {accuracy:.3f}"
)

print(
    f"Precision: {precision:.3f}"
)

print(
    f"Recall   : {recall:.3f}"
)

print(
    f"F1-score : {f1:.3f}"
)


# ============================================================
# 14. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Did Not Churn",
            "Churned"
        ],
        zero_division=0
    )
)


# ============================================================
# 15. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(
    cm
)


# ============================================================
# 16. CONFUSION MATRIX HEATMAP
# ============================================================

plt.figure(
    figsize=(7, 5)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Did Not Churn",
        "Churned"
    ],
    yticklabels=[
        "Did Not Churn",
        "Churned"
    ]
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.title(
    "Customer Churn Confusion Matrix"
)

plt.tight_layout()

plt.show()


# ============================================================
# 17. PREDICT A NEW CUSTOMER
# ============================================================

# New customer details:
#
# Tenure = 3 months
# Monthly Charges = $95
# Complaints = 4
# Contract = Month-to-month

new_customer = pd.DataFrame({

    "tenure": [3],

    "MonthlyCharges": [95],

    "Complaints": [4],

    "Contract_One year": [0],

    "Contract_Two year": [0]

})


# Make sure columns match training data
new_customer = new_customer[
    X.columns
]


# ============================================================
# 18. PREDICT NEW CUSTOMER
# ============================================================

new_prediction = model.predict(
    new_customer
)

new_churn_probability = model.predict_proba(
    new_customer
)[0][1]


# ============================================================
# 19. DISPLAY NEW CUSTOMER PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("NEW CUSTOMER PREDICTION")
print("=" * 60)

if new_prediction[0] == 1:

    print(
        "Prediction: WILL CHURN"
    )

else:

    print(
        "Prediction: WILL NOT CHURN"
    )


print(
    f"Churn Probability: "
    f"{new_churn_probability * 100:.1f}%"
)


# ============================================================
# 20. BUSINESS RECOMMENDATION
# ============================================================

if new_churn_probability >= 0.70:

    print(
        "Risk Level: HIGH"
    )

    print(
        "Recommendation: "
        "Offer a retention discount or contact the customer."
    )

elif new_churn_probability >= 0.40:

    print(
        "Risk Level: MEDIUM"
    )

    print(
        "Recommendation: "
        "Monitor the customer and provide engagement offers."
    )

else:

    print(
        "Risk Level: LOW"
    )

    print(
        "Recommendation: "
        "No immediate retention action is required."
    )


# ============================================================
# 21. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL PROJECT SUMMARY")
print("=" * 60)

print(
    f"Accuracy : {accuracy:.3f}"
)

print(
    f"Precision: {precision:.3f}"
)

print(
    f"Recall   : {recall:.3f}"
)

print(
    f"F1-score : {f1:.3f}"
)

print(
    f"\nNew Customer Churn Probability: "
    f"{new_churn_probability * 100:.1f}%"
)

print(
    "\nCustomer Churn Prediction Project Completed!"
)