# ============================================================
# HANDS-ON PROJECT 1 — HOUSE PRICE PREDICTION
# ============================================================
# Linear Regression
# Supervised Machine Learning
# Regression Problem
# No input CSV file required
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 2. CREATE HOUSE PRICE DATASET
# ============================================================

np.random.seed(42)

n_houses = 200


# ============================================================
# 3. CREATE HOUSE FEATURES
# ============================================================

Area = np.random.randint(
    500,
    4001,
    n_houses
)

Bedrooms = np.random.randint(
    1,
    6,
    n_houses
)

Age = np.random.randint(
    1,
    31,
    n_houses
)

Location = np.random.choice(
    [
        "City Center",
        "Suburban",
        "Outskirts"
    ],
    n_houses
)


# ============================================================
# 4. CREATE LOCATION EFFECT
# ============================================================

location_effect = np.where(
    Location == "City Center",
    500000,
    np.where(
        Location == "Suburban",
        250000,
        0
    )
)


# ============================================================
# 5. CREATE RANDOM NOISE
# ============================================================

noise = np.random.normal(
    0,
    100000,
    n_houses
)


# ============================================================
# 6. CREATE HOUSE PRICE
# ============================================================

Price = (
    3000 * Area
    + 500000 * Bedrooms
    - 25000 * Age
    + location_effect
    + noise
)


# ============================================================
# 7. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame({

    "Area": Area,

    "Bedrooms": Bedrooms,

    "Age": Age,

    "Location": Location,

    "Price": np.round(
        Price,
        0
    )

})


# ============================================================
# 8. DISPLAY DATASET
# ============================================================

print("=" * 70)
print("HOUSE PRICE DATASET")
print("=" * 70)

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

print("\nDataset Statistics:")

print(
    df.describe()
)


# ============================================================
# 9. ENCODE LOCATION COLUMN
# ============================================================

# Convert Location text into numerical dummy variables.
#
# We use drop_first=True to avoid multicollinearity.


df_encoded = pd.get_dummies(
    df,
    columns=[
        "Location"
    ],
    drop_first=True
)


print("\n" + "=" * 70)
print("ENCODED DATASET")
print("=" * 70)

print(
    df_encoded.head()
)


# ============================================================
# 10. SEPARATE FEATURES AND TARGET
# ============================================================

X = df_encoded.drop(
    columns=[
        "Price"
    ]
)

y = df_encoded[
    "Price"
]


print("\n" + "=" * 70)
print("FEATURES AND TARGET")
print("=" * 70)

print(
    "Features:"
)

print(
    X.columns.tolist()
)

print(
    "\nTarget: Price"
)


# ============================================================
# 11. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42
)


print("\n" + "=" * 70)
print("TRAIN-TEST SPLIT")
print("=" * 70)

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# ============================================================
# 12. CREATE LINEAR REGRESSION MODEL
# ============================================================

model = LinearRegression()


# ============================================================
# 13. TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)


print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETED")
print("=" * 70)


# ============================================================
# 14. MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(
    X_test
)


# ============================================================
# 15. CALCULATE MODEL PERFORMANCE
# ============================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)


rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)


r2 = r2_score(
    y_test,
    y_pred
)


# ============================================================
# 16. DISPLAY MODEL PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("----- MODEL PERFORMANCE (ON UNSEEN TEST DATA) -----")
print("=" * 70)

print(
    f"MAE  (avg error)          : ₹{mae:,.0f}"
)

print(
    f"RMSE (penalizes big miss) : ₹{rmse:,.0f}"
)

print(
    f"R2   : {r2:.3f}"
)


# ============================================================
# 17. DISPLAY MODEL COEFFICIENTS
# ============================================================

print("\n" + "=" * 70)
print("----- WHAT THE MODEL LEARNED (COEFFICIENTS) -----")
print("=" * 70)


coefficients = pd.DataFrame({

    "Feature": X.columns,

    "Coefficient": model.coef_

})


print(
    coefficients
)


# ============================================================
# 18. DISPLAY INTERCEPT
# ============================================================

print("\nModel Intercept:")

print(
    f"₹{model.intercept_:,.2f}"
)


# ============================================================
# 19. CREATE NEW HOUSE
# ============================================================

# New house details:
#
# Area       = 2000 sq ft
# Bedrooms   = 3
# Age        = 5 years
# Location   = City Center


new_house = pd.DataFrame({

    "Area": [2000],

    "Bedrooms": [3],

    "Age": [5],

    "Location": ["City Center"]

})


# ============================================================
# 20. ENCODE NEW HOUSE
# ============================================================

# Apply the same one-hot encoding approach.

new_house_encoded = pd.get_dummies(

    new_house,

    columns=[
        "Location"
    ],

    drop_first=True

)


# ============================================================
# 21. MATCH NEW HOUSE COLUMNS TO TRAINING COLUMNS
# ============================================================

# IMPORTANT:
#
# DO NOT use:
#
# new_house = new_house[X.columns]
#
# That causes the KeyError.
#
# Instead, reindex() creates any missing columns
# and fills them with 0.


new_house_encoded = new_house_encoded.reindex(

    columns=X.columns,

    fill_value=0

)


print("\n" + "=" * 70)
print("NEW HOUSE ENCODED DATA")
print("=" * 70)

print(
    new_house_encoded
)


# ============================================================
# 22. PREDICT NEW HOUSE PRICE
# ============================================================

new_price_prediction = model.predict(

    new_house_encoded

)


# ============================================================
# 23. DISPLAY NEW HOUSE PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("NEW HOUSE PRICE PREDICTION")
print("=" * 70)

print(
    "House Details:"
)

print(
    "Area       : 2000 sq ft"
)

print(
    "Bedrooms   : 3"
)

print(
    "Age        : 5 years"
)

print(
    "Location   : City Center"
)

print(
    f"\nPredicted House Price: "
    f"₹{new_price_prediction[0]:,.0f}"
)


# ============================================================
# 24. ACTUAL VS PREDICTED PRICE
# ============================================================

comparison = pd.DataFrame({

    "Actual Price": y_test.values,

    "Predicted Price": y_pred

})


print("\n" + "=" * 70)
print("ACTUAL VS PREDICTED PRICES")
print("=" * 70)

print(
    comparison.head(10)
)


# ============================================================
# 25. PLOT ACTUAL VS PREDICTED PRICES
# ============================================================

plt.figure(
    figsize=(8, 6)
)


plt.scatter(

    y_test,

    y_pred,

    alpha=0.7

)


# ============================================================
# 26. ADD PERFECT PREDICTION LINE
# ============================================================

min_price = min(

    y_test.min(),

    y_pred.min()

)

max_price = max(

    y_test.max(),

    y_pred.max()

)


plt.plot(

    [
        min_price,
        max_price
    ],

    [
        min_price,
        max_price
    ],

    linestyle="--"

)


# ============================================================
# 27. ADD PLOT LABELS
# ============================================================

plt.xlabel(
    "Actual House Price"
)

plt.ylabel(
    "Predicted House Price"
)

plt.title(
    "Actual vs Predicted House Prices"
)

plt.grid(
    True
)

plt.tight_layout()

plt.show()


# ============================================================
# 28. FINAL PROJECT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL PROJECT SUMMARY")
print("=" * 70)

print(
    "Algorithm: Linear Regression"
)

print(
    "Learning Type: Supervised Learning"
)

print(
    "Problem Type: Regression"
)

print(
    "Target Variable: Price"
)

print(
    "Features: Area, Bedrooms, Age, Location"
)

print(
    f"MAE: ₹{mae:,.0f}"
)

print(
    f"RMSE: ₹{rmse:,.0f}"
)

print(
    f"R2 Score: {r2:.3f}"
)

print(
    f"\nNew House Predicted Price: "
    f"₹{new_price_prediction[0]:,.0f}"
)

print(
    "\nHouse Price Prediction Project Completed Successfully!"
)