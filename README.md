# England Water Quality (`CCME_WQI`) — Machine Learning Project

## Project Overview
This project builds a multi-class classification pipeline to predict the **CCME Water Quality Index category (`CCME_WQI`)** of surface water samples in England (`Poor`, `Marginal`, `Fair`, `Good`, `Excellent`) using chemical/physical water measurements, waterbody type, and sampling date.

The main objective is to compare a simple baseline against five distinct supervised learning models using a leakage-free preprocessing pipeline, light hyperparameter tuning, multi-metric evaluation, and permutation feature importance.

## Dataset Details
- **File:** `England_dataset.csv` (located in the project root)
- **Full Size:** `2,129,198` rows × `14` columns (`0` missing values, `1,301` exact duplicate rows)
- **After Deduplication:** `2,127,897` rows
- **Working Sample:** Reproducible stratified sample of `50,000` rows (`random_state=42`) used so all models and cross-validated grid searches run quickly on a standard laptop while preserving the class distribution.
- **Target Variable:** `CCME_WQI` (5 classes: `Good`, `Excellent`, `Marginal`, `Fair`, `Poor`)
- **Input Features (12):**
  - **8 numerical water chemistry measurements:** `Ammonia (mg/l)`, `Biochemical Oxygen Demand (mg/l)`, `Dissolved Oxygen (mg/l)`, `Orthophosphate (mg/l)`, `pH (ph units)`, `Temperature (cel)`, `Nitrogen (mg/l)`, `Nitrate (mg/l)`
  - **1 categorical feature:** `Waterbody Type` (9 categories, e.g., `River`, `Effluent`, `Estuarine`, `Lake`)
  - **3 date-derived numerical features:** `Year`, `Month`, `DayOfYear` (extracted from `Date`)
- **Dropped Columns:**
  - `CCME_Values` — dropped to prevent target leakage, because `CCME_WQI` is directly thresholded from `CCME_Values`.
  - `Country` — constant value (`England`).
  - `Area` — high-cardinality location identifier (`48,642` unique values).
- **Train / Test Split:** **70% train (`35,000` rows) / 30% test (`15,000` rows)** using stratified splitting (`random_state=42`) before fitting any preprocessing transformers.

## Project Structure
- `ML_Project.ipynb` — Complete, runnable notebook covering data loading, EDA, preprocessing, baseline, 5 tuned models, evaluation plots, and feature importance.
- `England_dataset.csv` — Local dataset file used by the notebook.
- `requirements.txt` — Python libraries imported in the notebook.
- `README.md` — Project documentation, setup, and verified results.

## Setup & Installation
1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install jupyter
   ```

## How to Run
1. Ensure `England_dataset.csv` is in the same directory as `ML_Project.ipynb`.
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook ML_Project.ipynb
   ```
3. Run all cells from top to bottom via **Kernel → Restart & Run All**.

## Models & Workflow Summary
1. **Preprocessing (`ColumnTransformer` + `Pipeline`):**
   - Numerical features (11): `SimpleImputer(strategy="median")` → `StandardScaler()`
   - Categorical feature (1): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
   - Fitted strictly inside training folds via scikit-learn `Pipeline` to prevent data leakage.
2. **Baseline:** `DummyClassifier(strategy="most_frequent")`
3. **5 Tuned Models** (3-fold `GridSearchCV`, scoring by `f1_weighted`):
   - **Logistic Regression** — tuned `C` (`[0.1, 1.0, 10.0]`) → best: `C=10.0`
   - **Decision Tree** — tuned `max_depth` (`[8, 14, 20]`), `min_samples_leaf` (`[5, 20]`) → best: `max_depth=14, min_samples_leaf=5`
   - **Random Forest** (`n_estimators=100`) — tuned `max_depth` (`[14, 22]`), `min_samples_leaf` (`[2, 5]`) → best: `max_depth=22, min_samples_leaf=2`
   - **HistGradientBoosting** — tuned `learning_rate` (`[0.05, 0.1]`), `max_depth` (`[6, 10]`) → best: `learning_rate=0.05, max_depth=10`
   - **K-Nearest Neighbors (KNN)** — tuned `n_neighbors` (`[5, 11]`) → best: `n_neighbors=11`

## Key Results

### Test-Set Performance (`15,000` samples)

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | ROC-AUC (OvR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | **0.9907** | **0.9907** | **0.9907** | **0.9907** | 0.9965 |
| **HistGradientBoosting** | 0.9891 | 0.9891 | 0.9891 | 0.9891 | **0.9999** |
| **Random Forest** | 0.9812 | 0.9812 | 0.9812 | 0.9811 | 0.9995 |
| **Logistic Regression** | 0.9287 | 0.9288 | 0.9287 | 0.9285 | 0.9934 |
| **KNN** | 0.6416 | 0.6372 | 0.6416 | 0.6288 | 0.8357 |
| **Baseline (Dummy)** | 0.4316 | 0.1863 | 0.4316 | 0.2602 | 0.5000 |

### Top Influential Features (Permutation Importance on Best Model: Decision Tree)
Measured by mean decrease in weighted F1-score on the test set (`n_repeats=5`):
1. `Orthophosphate (mg/l)`: **0.6174** (±0.0021)
2. `Ammonia (mg/l)`: **0.2062** (±0.0021)
3. `Biochemical Oxygen Demand (mg/l)`: **0.0992** (±0.0019)
4. `Nitrogen (mg/l)`: **0.0283** (±0.0005)
5. `pH (ph units)`: **0.0113** (±0.0006)
6. `Dissolved Oxygen (mg/l)`: **0.0043** (±0.0003)
7. `Temperature (cel)`: **0.0010** (±0.0004)

Project Video

Watch our project presentation: https://drive.google.com/file/d/19iMLmJu5a0KyH5I_TDZULq0T-tAb5W14/view?usp=drive_link