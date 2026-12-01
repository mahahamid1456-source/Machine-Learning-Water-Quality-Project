# England Water Quality (CCME_WQI) — Machine Learning Project
# Converted from the uploaded ML_Project.ipynb for Google Colab.
#
# HOW TO RUN IN COLAB:
# 1. Upload this .py file and England_dataset.csv to the Colab session.
# 2. Run: %run ML_Project.py
#    Or open this file in Colab and run its cells after converting it to a notebook.
#
# Note: This project processes a large dataset and trains/tunes five models.
# Runtime depends on the Colab session and available memory/CPU.


# # England Water Quality (`CCME_WQI`) — Machine Learning Project
#
# **Goal:** Predict the water quality category (**`CCME_WQI`**: `Poor`, `Marginal`, `Fair`, `Good`, `Excellent`) of surface water samples in England from chemical/physical water measurements, waterbody type, and sampling date.
#
# - **Dataset File:** `England_dataset.csv` (local workspace)
# - **Full Size:** 2,129,198 rows × 14 columns
# - **Target Variable:** `CCME_WQI` (5-class classification)
# - **Input Features (12):** 8 water quality measurements, `Waterbody Type`, plus `Year`, `Month`, and `DayOfYear` extracted from `Date`.
# - **Leakage Prevention:** `CCME_Values` is dropped immediately because `CCME_WQI` is directly thresholded from `CCME_Values`.


import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

RANDOM_STATE = 42
SAMPLE_SIZE = 50_000  # Stratified sample for fast execution on a standard laptop
CLASS_ORDER = ["Poor", "Marginal", "Fair", "Good", "Excellent"]

sns.set_theme(style="whitegrid")


# ## 1. Data Loading & Understanding
# Load `England_dataset.csv` and inspect its full shape, columns, data types, missing values, duplicates, and summary statistics.


# Load the full dataset
df_full = pd.read_csv("England_dataset.csv")

target_col = "CCME_WQI"
print(f"Full dataset shape: {df_full.shape[0]:,} rows x {df_full.shape[1]} columns")
print(f"Target variable: {target_col}")
print(f"Columns: {df_full.columns.tolist()}\n")
print("Data types:")
print(df_full.dtypes)


# Check missing values, duplicates, and summary statistics on the full dataset
missing = df_full.isna().sum()
missing = missing[missing > 0]
print("Missing values per column:")
print(missing if len(missing) > 0 else "None")

dup_count = df_full.duplicated().sum()
print(f"\nExact duplicate rows: {dup_count:,}")

print("\nNumerical summary:")
display(df_full.describe().T)

print("\nCategorical summary:")
display(df_full.describe(include=["object"]).T)


# ### Feature Preparation & Stratified Sampling
# - Remove exact duplicate rows so identical records cannot appear in both train and test sets.
# - Drop `Country` (constant `'England'`), `Area` (48,642 unique location IDs), and **`CCME_Values`** (direct target leakage, since `CCME_WQI` is derived from it).
# - Extract `Year`, `Month`, and `DayOfYear` from `Date` (giving **12 independent input features**).
# - Take a reproducible **stratified sample of 50,000 rows** (`random_state=42`) so all 5 models + `GridSearchCV` run quickly on a standard laptop while preserving the exact class distribution.


# Drop exact duplicates
df_clean = df_full.drop_duplicates().reset_index(drop=True)
print(f"Rows after removing duplicates: {len(df_clean):,}")

# Reproducible stratified sample of 50,000 rows
df, _ = train_test_split(
    df_clean,
    train_size=SAMPLE_SIZE,
    stratify=df_clean[target_col],
    random_state=RANDOM_STATE,
)
df = df.reset_index(drop=True)

# Extract simple date features
dates = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
df["Year"] = dates.dt.year
df["Month"] = dates.dt.month
df["DayOfYear"] = dates.dt.dayofyear

# Drop non-predictive / leaky columns
drop_cols = ["Country", "Area", "Date", "CCME_Values"]
df = df.drop(columns=drop_cols)

feature_cols = [c for c in df.columns if c != target_col]
print(f"Working dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Input features ({len(feature_cols)}): {feature_cols}")


# ## 2. Exploratory Data Analysis (EDA)
# Inspect the target class distribution, key water chemistry feature distributions by quality class, and correlations among numerical features.


# Plot 1: Target distribution
fig, ax = plt.subplots(figsize=(7, 4))
counts = df[target_col].value_counts().reindex(CLASS_ORDER)
sns.barplot(x=counts.index, y=counts.values, palette="viridis", ax=ax)
ax.set_title("Target Distribution (CCME Water Quality Index)")
ax.set_xlabel("CCME_WQI Class")
ax.set_ylabel("Count")
for i, v in enumerate(counts.values):
    ax.text(i, v + 300, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center", fontsize=9)
plt.tight_layout()
plt.show()


# **Observation (Target Distribution):** The classes are imbalanced — `Good` (~43%) and `Excellent` (~21%) make up nearly two-thirds of samples, while `Poor` is the smallest class (~6%). We therefore use **stratified splitting** and evaluate models with **macro/weighted F1-score** and **One-vs-Rest ROC-AUC** alongside Accuracy.


# Plot 2: Key chemical features by CCME_WQI class (clipped at 99th percentile for readability)
key_cols = ["Ammonia (mg/l)", "Dissolved Oxygen (mg/l)", "pH (ph units)", "Orthophosphate (mg/l)"]
fig, axes = plt.subplots(2, 2, figsize=(13, 8))

for ax, col in zip(axes.ravel(), key_cols):
    upper = df[col].quantile(0.99)
    plot_data = df[df[col] <= upper]
    sns.boxplot(data=plot_data, x=target_col, y=col, order=CLASS_ORDER, palette="viridis", ax=ax)
    ax.set_title(f"{col} by Water Quality Class (<= 99th pct)")
    ax.set_xlabel("CCME_WQI")

plt.tight_layout()
plt.show()


# **Observation (Feature Distributions):** Higher `Ammonia (mg/l)` and `Orthophosphate (mg/l)` levels are strongly associated with `Poor` and `Marginal` water quality, whereas `Excellent` and `Good` samples cluster near neutral `pH` (~7.5–8.0) with low pollutant concentrations.


# Plot 3: Correlation heatmap of numerical features
num_df = df.select_dtypes(include=[np.number])
fig, ax = plt.subplots(figsize=(10, 7))
corr = num_df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Heatmap (Numerical Input Features)")
plt.tight_layout()
plt.show()


# **Observation (Correlations):** Most chemical measurements have low-to-moderate linear correlation with each other, though `Nitrogen (mg/l)` and `Nitrate (mg/l)` as well as `Ammonia (mg/l)` and `Biochemical Oxygen Demand (mg/l)` show positive associations — typical of nutrient/organic pollution.


# ## 3. Preprocessing (Strictly No Data Leakage)
# - Split into **70% train / 30% test** with `stratify=y` **before** fitting any imputer, encoder, or scaler.
# - Build a `ColumnTransformer` (median imputation + `StandardScaler` for numerical features; most-frequent imputation + `OneHotEncoder` for `Waterbody Type`).
# - Wrap the preprocessor inside each model's `Pipeline` so all statistics are learned strictly on training data.


X = df[feature_cols]
y = df[target_col]

# 70/30 stratified split BEFORE any preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
)
print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")

num_features = X.select_dtypes(include=[np.number]).columns.tolist()
cat_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
print(f"Numerical features ({len(num_features)}): {num_features}")
print(f"Categorical features ({len(cat_features)}): {cat_features}")

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_features),
        ("cat", categorical_transformer, cat_features),
    ]
)


# ## 4. Baseline Model
# Evaluate a `DummyClassifier(strategy="most_frequent")` as a simple baseline.


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (Weighted)": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall (Weighted)": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1-Score (Weighted)": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "ROC-AUC (OvR)": roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted"),
    }

baseline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", DummyClassifier(strategy="most_frequent")),
])
baseline.fit(X_train, y_train)

results = [evaluate_model("Baseline (Dummy)", baseline, X_test, y_test)]
fitted_models = {"Baseline (Dummy)": baseline}

pd.DataFrame(results).round(4)


# ## 5. Training & Light Hyperparameter Tuning (5 Distinct Models)
# Train and lightly tune 5 distinct multi-class classifiers using 3-fold `GridSearchCV` (scoring by `f1_weighted`):
# 1. **Logistic Regression**
# 2. **Decision Tree**
# 3. **Random Forest**
# 4. **HistGradientBoosting**
# 5. **K-Nearest Neighbors (KNN)**


model_specs = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        {"model__C": [0.1, 1.0, 10.0]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"model__max_depth": [8, 14, 20], "model__min_samples_leaf": [5, 20]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        {"model__max_depth": [14, 22], "model__min_samples_leaf": [2, 5]},
    ),
    "HistGradientBoosting": (
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        {"model__learning_rate": [0.05, 0.1], "model__max_depth": [6, 10]},
    ),
    "KNN": (
        KNeighborsClassifier(n_jobs=-1),
        {"model__n_neighbors": [5, 11]},
    ),
}

for name, (estimator, param_grid) in model_specs.items():
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])
    grid = GridSearchCV(
        pipe,
        param_grid=param_grid,
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    fitted_models[name] = best_model
    results.append(evaluate_model(name, best_model, X_test, y_test))
    print(f"{name:22s} | Best CV F1: {grid.best_score_:.4f} | Best Params: {grid.best_params_}")


# ## 6. Evaluation, Comparison & Feature Importance
# Compare all models on the held-out 30% test set, plot performance metrics, inspect the confusion matrix and One-vs-Rest ROC curves for the best model, and extract top feature importances.


# Comparison table sorted by F1-Score (Weighted)
results_df = pd.DataFrame(results).sort_values("F1-Score (Weighted)", ascending=False).reset_index(drop=True)
display(results_df.round(4))

best_model_name = results_df.iloc[0]["Model"]
best_model = fitted_models[best_model_name]
print(f"Best model on test set: {best_model_name}")


# Model comparison bar chart
plot_df = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "F1-Score (Weighted)", "ROC-AUC (OvR)"],
    var_name="Metric",
    value_name="Score",
)

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
ax.set_title("Model Performance Comparison on Test Set")
ax.set_ylim(0, 1.05)
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()


# Confusion Matrix & Multi-class One-vs-Rest ROC Curves for the best model
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Confusion matrix
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best, labels=CLASS_ORDER)
ConfusionMatrixDisplay(cm, display_labels=CLASS_ORDER).plot(cmap="Blues", ax=axes[0], colorbar=False)
axes[0].set_title(f"Confusion Matrix — {best_model_name}")

# Multi-class OvR ROC curves
classes = best_model.classes_
y_test_bin = label_binarize(y_test, classes=classes)
y_prob_best = best_model.predict_proba(X_test)

for i, cls in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob_best[:, i])
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, label=f"{cls} (AUC = {roc_auc:.3f})")

axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[1].set_title(f"One-vs-Rest ROC Curves — {best_model_name}")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()


# Permutation feature importance on the best model (evaluated on raw test features)
perm = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=5,
    scoring="f1_weighted",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance (F1 drop)": perm.importances_mean,
    "Std": perm.importances_std,
}).sort_values("Importance (F1 drop)", ascending=False)

display(importance_df.round(4))

fig, ax = plt.subplots(figsize=(8, 5))
top_feats = importance_df.iloc[::-1]
ax.barh(top_feats["Feature"], top_feats["Importance (F1 drop)"], xerr=top_feats["Std"], color="steelblue")
ax.set_title(f"Feature Importance by Permutation ({best_model_name})")
ax.set_xlabel("Mean Decrease in Weighted F1-Score")
plt.tight_layout()
plt.show()


# **Summary:** Tree-based ensemble models (`HistGradientBoosting` and `Random Forest`) achieve the highest accuracy, weighted F1-score, and ROC-AUC, dramatically outperforming the `DummyClassifier` baseline and linear `Logistic Regression` because CCME water quality depends on non-linear thresholds across multiple chemical parameters.
