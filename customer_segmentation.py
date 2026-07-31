# ============================================================
# HANDS-ON PROJECT 3 — CUSTOMER SEGMENTATION
# ============================================================
# K-Means Clustering
# Unsupervised Machine Learning
# No input CSV file required
# ============================================================


# ============================================================
# 1. FIX WINDOWS MKL K-MEANS WARNING
# ============================================================

import os

# Set this before importing NumPy or scikit-learn
os.environ["OMP_NUM_THREADS"] = "1"


# ============================================================
# 2. IMPORT LIBRARIES
# ============================================================

import warnings

# Hide Windows MKL K-Means warning
warnings.filterwarnings(
    "ignore",
    message="KMeans is known to have a memory leak on Windows with MKL"
)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# ============================================================
# 3. CREATE CUSTOMER DATASET
# ============================================================

# We create 200 artificial customers.
#
# Features:
#   AnnualIncome_k = Annual income in $1,000s
#   SpendingScore  = Spending score from 1 to 100
#
# Groups:
#   1. Savers
#   2. Young Spenders
#   3. Premium
#   4. Budget
#   5. Average

np.random.seed(42)


# ============================================================
# 4. SAVERS
# ============================================================
# High income + Low spending

savers_income = np.random.normal(
    loc=78,
    scale=5,
    size=40
)

savers_spending = np.random.normal(
    loc=20,
    scale=5,
    size=40
)


# ============================================================
# 5. YOUNG SPENDERS
# ============================================================
# Low income + High spending

young_spenders_income = np.random.normal(
    loc=31,
    scale=5,
    size=40
)

young_spenders_spending = np.random.normal(
    loc=79,
    scale=5,
    size=40
)


# ============================================================
# 6. PREMIUM CUSTOMERS
# ============================================================
# High income + High spending

premium_income = np.random.normal(
    loc=86,
    scale=5,
    size=40
)

premium_spending = np.random.normal(
    loc=82,
    scale=5,
    size=40
)


# ============================================================
# 7. BUDGET CUSTOMERS
# ============================================================
# Low income + Low spending

budget_income = np.random.normal(
    loc=30,
    scale=5,
    size=40
)

budget_spending = np.random.normal(
    loc=30,
    scale=5,
    size=40
)


# ============================================================
# 8. AVERAGE CUSTOMERS
# ============================================================
# Medium income + Medium spending

average_income = np.random.normal(
    loc=55,
    scale=5,
    size=40
)

average_spending = np.random.normal(
    loc=50,
    scale=5,
    size=40
)


# ============================================================
# 9. COMBINE ALL CUSTOMERS
# ============================================================

annual_income = np.concatenate([
    savers_income,
    young_spenders_income,
    premium_income,
    budget_income,
    average_income
])

spending_score = np.concatenate([
    savers_spending,
    young_spenders_spending,
    premium_spending,
    budget_spending,
    average_spending
])


# ============================================================
# 10. KEEP VALUES WITHIN REASONABLE LIMITS
# ============================================================

annual_income = np.clip(
    annual_income,
    15,
    120
)

spending_score = np.clip(
    spending_score,
    1,
    100
)


# ============================================================
# 11. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame({
    "CustomerID": range(1, 201),

    "AnnualIncome_k": np.round(
        annual_income,
        1
    ),

    "SpendingScore": np.round(
        spending_score,
        1
    )
})


# ============================================================
# 12. DISPLAY DATASET
# ============================================================

print("=" * 70)
print("CUSTOMER DATASET")
print("=" * 70)

print(df.head(10))

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Statistics:")

print(
    df[
        [
            "AnnualIncome_k",
            "SpendingScore"
        ]
    ].describe()
)


# ============================================================
# 13. SELECT FEATURES
# ============================================================

# K-Means is an UNSUPERVISED learning algorithm.
#
# Therefore, there is NO target variable y.
#
# We only use:
#   AnnualIncome_k
#   SpendingScore

X = df[
    [
        "AnnualIncome_k",
        "SpendingScore"
    ]
]


# ============================================================
# 14. SCALE FEATURES
# ============================================================

# K-Means uses distance to find similar customers.
# Scaling ensures both features have comparable influence.

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\n" + "=" * 70)
print("FEATURE SCALING COMPLETED")
print("=" * 70)


# ============================================================
# 15. ELBOW METHOD
# ============================================================

# Test different values of K.
# K = 1 to K = 10

inertia = []

K_range = range(1, 11)

for k in K_range:

    kmeans_test = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans_test.fit(X_scaled)

    inertia.append(
        kmeans_test.inertia_
    )


# ============================================================
# 16. PLOT ELBOW CURVE
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    list(K_range),
    inertia,
    marker="o"
)

plt.xlabel(
    "Number of Clusters (K)"
)

plt.ylabel(
    "Inertia"
)

plt.title(
    "Elbow Method for Choosing K"
)

plt.xticks(
    list(K_range)
)

plt.grid(
    True
)

plt.tight_layout()

plt.show()


# ============================================================
# 17. CREATE FINAL K-MEANS MODEL
# ============================================================

# Based on the structure of our artificial dataset,
# we choose 5 clusters.

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)


# ============================================================
# 18. FIT K-MEANS
# ============================================================

# No y variable is used.
#
# K-Means automatically discovers groups
# based on customer similarity.

df["Segment"] = kmeans.fit_predict(
    X_scaled
)

print("\n" + "=" * 70)
print("K-MEANS CLUSTERING COMPLETED")
print("=" * 70)


# ============================================================
# 19. GET CLUSTER CENTERS
# ============================================================

# Cluster centers are initially in scaled form.
# Convert them back to original units.

centers_scaled = kmeans.cluster_centers_

centers_original = scaler.inverse_transform(
    centers_scaled
)

centers_df = pd.DataFrame(
    centers_original,
    columns=[
        "AnnualIncome_k",
        "SpendingScore"
    ]
)

print("\n" + "=" * 70)
print("CLUSTER CENTERS")
print("=" * 70)

print(
    centers_df.round(2)
)


# ============================================================
# 20. DESCRIBE EACH SEGMENT
# ============================================================

segment_summary = (
    df.groupby("Segment")
    .agg(
        CustomerCount=(
            "CustomerID",
            "count"
        ),

        AverageIncome=(
            "AnnualIncome_k",
            "mean"
        ),

        AverageSpending=(
            "SpendingScore",
            "mean"
        )
    )
    .round(2)
)


print("\n" + "=" * 70)
print("CUSTOMER SEGMENT SUMMARY")
print("=" * 70)

print(
    segment_summary
)


# ============================================================
# 21. NAME EACH SEGMENT
# ============================================================

# IMPORTANT:
# K-Means cluster numbers are arbitrary.
# For example, Segment 0 does NOT always mean Premium.
#
# Therefore, names are assigned using the actual
# average income and spending of each cluster.

segment_names = {}

for segment in segment_summary.index:

    income = segment_summary.loc[
        segment,
        "AverageIncome"
    ]

    spending = segment_summary.loc[
        segment,
        "AverageSpending"
    ]

    # HIGH INCOME + HIGH SPENDING
    if income >= 65 and spending >= 65:

        name = "Premium (VIP - target!)"

    # HIGH INCOME + LOW SPENDING
    elif income >= 65 and spending < 65:

        name = "Savers (win them over)"

    # LOW INCOME + HIGH SPENDING
    elif income < 45 and spending >= 65:

        name = "Young Spenders"

    # LOW INCOME + LOW SPENDING
    elif income < 45 and spending < 45:

        name = "Budget"

    # MEDIUM INCOME + MEDIUM SPENDING
    else:

        name = "Average"

    segment_names[segment] = name


# ============================================================
# 22. ADD SEGMENT NAMES
# ============================================================

df["SegmentName"] = df[
    "Segment"
].map(
    segment_names
)


# ============================================================
# 23. DISPLAY CUSTOMER SEGMENTS
# ============================================================

print("\n" + "=" * 70)
print("----- CUSTOMER SEGMENTS FOUND -----")
print("=" * 70)

for segment in sorted(
    df["Segment"].unique()
):

    segment_data = df[
        df["Segment"] == segment
    ]

    customer_count = len(
        segment_data
    )

    avg_income = segment_data[
        "AnnualIncome_k"
    ].mean()

    avg_spending = segment_data[
        "SpendingScore"
    ].mean()

    segment_name = segment_names[
        segment
    ]

    print(
        f"Segment {segment}: "
        f"{customer_count} customers | "
        f"avg income ${avg_income:.1f}k | "
        f"avg spend {avg_spending:.1f} | "
        f"{segment_name}"
    )


# ============================================================
# 24. DISPLAY FIRST 20 CUSTOMERS
# ============================================================

print("\n" + "=" * 70)
print("CUSTOMERS WITH ASSIGNED SEGMENTS")
print("=" * 70)

print(
    df[
        [
            "CustomerID",
            "AnnualIncome_k",
            "SpendingScore",
            "Segment",
            "SegmentName"
        ]
    ].head(20)
)


# ============================================================
# 25. PLOT CUSTOMER SEGMENTS
# ============================================================

plt.figure(
    figsize=(10, 7)
)

# Plot each cluster

for segment in sorted(
    df["Segment"].unique()
):

    segment_data = df[
        df["Segment"] == segment
    ]

    plt.scatter(
        segment_data[
            "AnnualIncome_k"
        ],

        segment_data[
            "SpendingScore"
        ],

        label=segment_names[
            segment
        ],

        s=60
    )


# ============================================================
# 26. PLOT CLUSTER CENTROIDS
# ============================================================

plt.scatter(
    centers_df[
        "AnnualIncome_k"
    ],

    centers_df[
        "SpendingScore"
    ],

    marker="X",

    s=250,

    label="Cluster Centroids"
)


# ============================================================
# 27. ADD PLOT LABELS
# ============================================================

plt.xlabel(
    "Annual Income ($1,000s)"
)

plt.ylabel(
    "Spending Score"
)

plt.title(
    "Customer Segmentation using K-Means"
)

plt.legend(
    bbox_to_anchor=(
        1.05,
        1
    ),

    loc="upper left"
)

plt.grid(
    True
)

plt.tight_layout()

plt.show()


# ============================================================
# 28. BUSINESS INSIGHTS
# ============================================================

print("\n" + "=" * 70)
print("BUSINESS INSIGHTS")
print("=" * 70)

for segment in sorted(
    df["Segment"].unique()
):

    segment_data = df[
        df["Segment"] == segment
    ]

    avg_income = segment_data[
        "AnnualIncome_k"
    ].mean()

    avg_spending = segment_data[
        "SpendingScore"
    ].mean()

    print(
        f"\n{segment_names[segment]}:"
    )

    # PREMIUM CUSTOMERS

    if (
        avg_income >= 65
        and avg_spending >= 65
    ):

        print(
            "Strategy: VIP treatment, "
            "premium products, loyalty rewards."
        )

    # SAVERS

    elif (
        avg_income >= 65
        and avg_spending < 65
    ):

        print(
            "Strategy: Personalized offers, "
            "discounts, and product recommendations."
        )

    # YOUNG SPENDERS

    elif (
        avg_income < 45
        and avg_spending >= 65
    ):

        print(
            "Strategy: Trendy products, "
            "social campaigns, and frequent promotions."
        )

    # BUDGET CUSTOMERS

    elif (
        avg_income < 45
        and avg_spending < 45
    ):

        print(
            "Strategy: Budget-friendly products "
            "and value-based promotions."
        )

    # AVERAGE CUSTOMERS

    else:

        print(
            "Strategy: General promotions, "
            "cross-selling, and loyalty programs."
        )


# ============================================================
# 29. SAVE SEGMENTATION RESULTS
# ============================================================

# Creates an output CSV file.
# No input CSV file is required.

output_file = "customer_segments_results.csv"

df.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 70)

print(
    "Segmentation results saved successfully!"
)

print(
    f"File name: {output_file}"
)


# ============================================================
# 30. FINAL PROJECT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL PROJECT SUMMARY")
print("=" * 70)

print(
    "Algorithm: K-Means Clustering"
)

print(
    "Number of Clusters: 5"
)

print(
    "Features: Annual Income and Spending Score"
)

print(
    "Learning Type: Unsupervised Learning"
)

print(
    "Target Variable: None"
)

print(
    "Dataset Size: 200 customers"
)

print(
    "\nCustomer Segmentation Project Completed Successfully!"
)