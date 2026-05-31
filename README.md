# Customer Retail Prediction

**Author:** Kanika Sharma  

**Project type:** Final Machine Learning Project  

**Deliverable:** End-to-end binary classification pipeline in `Customer_Retail_Prediction.ipynb`

---

## Table of Contents

1. [Abstract](#abstract)
2. [Problem Statement](#problem-statement)
3. [Dataset Description](#dataset-description)
4. [Objectives](#objectives)
5. [Solution Methodology](#solution-methodology)
6. [What Was Done — Step by Step](#what-was-done--step-by-step)
7. [Models and Algorithms](#models-and-algorithms)
8. [Results](#results)
9. [Significance and Business Value](#significance-and-business-value)
10. [Discussion](#discussion)
11. [Project Structure](#project-structure)
12. [How to Run](#how-to-run)
13. [Dependencies](#dependencies)
14. [Conclusion](#conclusion)

---

## Abstract

This project applies supervised machine learning to **online retail transaction data** in order to classify each purchase line as either a **high-value** or **low-value** transaction. Using three classical classifiers—**Logistic Regression**, **Decision Tree**, and **K-Nearest Neighbors (KNN)**—the work compares model performance on a cleaned subset of the well-known **Online Retail** dataset.

The complete workflow was designed and implemented by **Kanika Sharma**, covering data loading, preprocessing, exploratory visualization, feature encoding, model training, and evaluation with accuracy scores and confusion matrices. The notebook is structured as a reproducible, step-numbered pipeline suitable for coursework presentation, portfolio review, and as a foundation for more advanced customer analytics.

---

## Problem Statement

### Business context

Modern retailers collect millions of rows of transactional data: invoice numbers, product codes, quantities, unit prices, timestamps, customer IDs, and shipping countries. Not every line item contributes equally to revenue or strategic goals. Marketing teams want to **identify high-value purchases** for targeted promotions; operations teams want to understand **which regions and order sizes** correlate with premium products; and data science teams need **baseline models** that turn raw logs into actionable segments.

### Technical formulation

This project frames the business question as a **binary classification** problem:

- **Input (features):** `Quantity`, `UnitPrice`, and `Country` (encoded numerically)
- **Output (target):** `HighValue` — a label indicating whether the transaction’s unit price is above or below the dataset median

| Class label | Name | Definition |
|-------------|------|------------|
| `0` | Low-value purchase | `UnitPrice` ≤ median unit price |
| `1` | High-value purchase | `UnitPrice` > median unit price |

In the executed notebook run, the **median unit price was £1.95**, splitting the cleaned data into approximately **210,780** low-value and **187,104** high-value records—a reasonably balanced target for classification experiments.

### Why classification?

Classification outputs are easy to interpret for non-technical stakeholders (high vs low), integrate with dashboards, and allow side-by-side comparison of multiple algorithms under the same train/test protocol. The project deliberately uses interpretable, widely taught models rather than black-box ensembles, which aligns with educational goals and transparent reporting.

---

## Dataset Description

### Source

The project uses the **Online Retail** dataset, a public benchmark often associated with UCI Machine Learning Repository and Kaggle. It contains real transaction line items from a UK-based online gift retailer operating between **December 2010 and December 2011**.

### Raw schema

Each row represents one product line on an invoice (not one full basket). The notebook expects these columns:

| Column | Description |
|--------|-------------|
| `InvoiceNo` | Invoice number; cancelled orders prefixed with `C` |
| `StockCode` | Product code |
| `Description` | Product name |
| `Quantity` | Units purchased on that line |
| `InvoiceDate` | Date and time of transaction |
| `UnitPrice` | Price per unit (£) |
| `CustomerID` | Unique customer identifier |
| `Country` | Country of delivery |

### Data scale (from notebook execution)

| Stage | Row count |
|-------|-----------|
| Raw load | **541,909** |
| After cleaning | **397,884** |
| Modeling sample | **15,000** (random sample for training speed) |
| Training set | **12,000** (80%) |
| Test set | **3,000** (20%) |

Roughly **26% of raw rows were removed** during cleaning, primarily due to cancelled invoices, invalid quantities/prices, and missing customer IDs—typical noise in real retail exports.

---

## Objectives

1. **Clean** raw retail data using domain-appropriate rules (cancellations, invalid values, missing customers).
2. **Engineer** a binary target variable representing purchase value tier.
3. **Explore** distributions of class balance, quantity, and geographic concentration.
4. **Train and compare** three supervised classifiers under identical splits and metrics.
5. **Evaluate** models with test-set accuracy and confusion matrices.
6. **Visualize** findings and export plots for reports and presentations.
7. **Document** limitations honestly, especially around target definition and model generalization.

---

## Solution Methodology

The solution follows the **CRISP-DM** style pipeline: understand data → prepare → model → evaluate → communicate. All logic lives in a single notebook with ten numbered steps plus a final summary.

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│ Load CSV    │───▶│ Clean &      │───▶│ Encode      │───▶│ Define       │
│ (Colab)     │    │ filter rows  │    │ Country     │    │ HighValue    │
└─────────────┘    └──────────────┘    └─────────────┘    └──────────────┘
                                                                    │
┌─────────────┐    ┌──────────────┐    ┌─────────────┐              ▼
│ Compare &   │◀───│ Confusion    │◀───│ Train 3     │◀─── ┌──────────────┐
│ summarize   │    │ matrices     │    │ classifiers │    │ EDA + split  │
└─────────────┘    └──────────────┘    └─────────────┘    │ 80/20        │
                                                            └──────────────┘
```

### Design choices

| Choice | Rationale |
|--------|-----------|
| Median-based target | Simple, interpretable threshold; yields near-balanced classes |
| Label encoding for `Country` | Required for sklearn models that expect numeric inputs |
| 15k row sample | Reduces training time in Colab while preserving class proportions via stratification |
| `max_depth=5` on Decision Tree | Limits overfitting on small feature set |
| `n_neighbors=5` for KNN | Standard default; balances bias and variance |
| `stratify=y` in `train_test_split` | Keeps class ratio consistent in train and test |
| `random_state=42` | Reproducible splits and model initialization |

---

## What Was Done — Step by Step

The following sections mirror the notebook structure implemented by **Kanika Sharma**.

### Step 1 — Import libraries

Core stack: **pandas** (data frames), **NumPy** (numerics), **Matplotlib** (plots), **scikit-learn** (preprocessing, models, metrics). Warnings are suppressed for cleaner Colab output.

### Step 2 — Load dataset

The notebook prompts for CSV upload via `google.colab.files` (Google Colab workflow). After upload, it prints filename, shape, column names, and `head()` for verification.

### Step 3 — Handle missing values and invalid records

Cleaning rules applied in sequence:

1. **Remove cancelled orders** — Drop rows where `InvoiceNo` starts with `'C'` (credit notes / cancellations).
2. **Remove invalid economics** — Keep only rows with `Quantity > 0` and `UnitPrice > 0`.
3. **Remove anonymous customers** — Drop rows with missing `CustomerID` (cannot link to customer-level analytics later).
4. **Impute descriptions** — Fill missing `Description` with `'Unknown'`.

Before/after null counts and final shape are printed for auditability.

### Step 4 — Encode categorical columns

A modeling dataframe `df_model` retains `Quantity`, `UnitPrice`, and `Country`. **`LabelEncoder`** maps each country string to an integer (`Country_Encoded`). A sample table shows the first ten country-to-integer mappings for transparency.

### Step 5 — Create target variable

```text
HighValue = 1  if  UnitPrice > median(UnitPrice)
HighValue = 0  otherwise
```

Class counts and median price are printed. This step defines the supervised learning label used in all subsequent training.

### Step 6 — Visualize customer data

Three-panel figure (`customer_distribution.png`, 150 DPI):

1. **Purchase value distribution** — Bar chart of low vs high value counts with annotated totals.
2. **Quantity distribution** — Histogram with quantities clipped at 50 to reduce outlier skew on the x-axis.
3. **Top 10 countries** — Horizontal bar chart of order volume by country (UK typically dominates in this dataset).

### Step 7 — Train/test split

- Random sample of **15,000** rows (`random_state=42`).
- Features **X:** `Quantity`, `UnitPrice`, `Country_Encoded`.
- Target **y:** `HighValue`.
- **80% train / 20% test**, stratified by `y`.

### Steps 8–8c — Train three models

Each model is fit on `X_train`, predicted on `X_test`, and scored with **accuracy**. Progress is printed per model.

### Step 9 — Confusion matrices

Side-by-side confusion matrices for all three models (`confusion_matrices.png`), with display labels **Low Value** and **High Value**, using sklearn’s `ConfusionMatrixDisplay`.

### Step 10 — Model comparison chart

Bar chart of test accuracies (`model_comparison.png`) with percentage labels, grid lines, reference line at best accuracy, and **gold border** highlighting the top-performing bar.

### Final summary

Printed table of model names and accuracies, declaration of best model, and list of saved image files.

---

## Models and Algorithms

### 1. Logistic Regression

- **Type:** Linear probabilistic classifier
- **Configuration:** `LogisticRegression(max_iter=1000, random_state=42)`
- **Strengths:** Fast, interpretable coefficients, strong baseline for binary problems
- **Role in project:** Often selected as “best” when tied on accuracy due to simplicity and interpretability

### 2. Decision Tree Classifier

- **Type:** Non-linear, rule-based partition of feature space
- **Configuration:** `DecisionTreeClassifier(max_depth=5, random_state=42)`
- **Strengths:** Captures interactions without explicit feature engineering; easy to visualize as rules
- **Role in project:** Tests whether non-linear splits improve over a linear boundary

### 3. K-Nearest Neighbors (KNN)

- **Type:** Instance-based, distance-driven classifier
- **Configuration:** `KNeighborsClassifier(n_neighbors=5)`
- **Strengths:** No explicit training phase beyond storing data; flexible decision boundaries
- **Role in project:** Provides a non-parametric contrast; slightly lower accuracy in this run suggests sensitivity to scale and local noise

### Evaluation metric

**Accuracy** = (correct predictions) / (total test predictions)

While accuracy is intuitive for balanced classes, the discussion section notes when additional metrics would be needed in production.

---

## Results

### Test-set performance (3,000 held-out samples)

| Rank | Model | Test accuracy |
|------|-------|----------------|
| 1 (tie) | Logistic Regression | **100.00%** |
| 1 (tie) | Decision Tree | **100.00%** |
| 3 | KNN | **98.87%** |

**Selected best model:** Logistic Regression (highest accuracy; preferred when tied because of interpretability and efficiency).

### Generated artifacts

| File | Content |
|------|---------|
| `customer_distribution.png` | Class balance, quantity histogram, top countries |
| `confusion_matrices.png` | Per-model confusion matrices on test data |
| `model_comparison.png` | Bar chart comparing the three accuracies |

### Interpretation of numbers

On the test split, **Logistic Regression and Decision Tree classified every example correctly** in the recorded run. **KNN misclassified a small fraction** (~1.13% error rate), likely on borderline cases near the price median or where quantity/country combinations created ambiguous neighborhoods in feature space.

These results demonstrate that the chosen features and target are **highly separable** under the current label definition—but they also signal that the problem may be **too easy** unless the target is redefined (see Discussion).

---

## Significance and Business Value

### For retail and e-commerce

- **Segmentation:** High-value flags can feed email campaigns, loyalty tiers, or merchandising dashboards.
- **Geographic insight:** Country encoding plus EDA highlights where premium-priced items concentrate.
- **Operational data quality:** The cleaning stage shows how much real-world data must be discarded before modeling—a lesson often underestimated in coursework.

### For machine learning education

- Demonstrates a **complete supervised pipeline** from CSV to model comparison.
- Contrasts **linear**, **tree-based**, and **instance-based** learners on the same features.
- Reinforces good practices: reproducible seeds, stratified splits, held-out test set, and saved visualizations.

### For portfolio and career context

This project, authored by **Kanika Sharma**, showcases ability to:

- Work with messy transactional data
- Apply scikit-learn end-to-end
- Communicate results with tables and plots
- Critically evaluate one’s own methodology (limitations section)

---

## Discussion

### What worked well

1. **Structured notebook** — Numbered steps make the project easy to grade, demo, or extend.
2. **Domain-aware cleaning** — Removing cancellations and invalid prices reflects how practitioners treat retail exports.
3. **Balanced target** — Roughly 53% / 47% split avoids severe class imbalance that would distort accuracy alone.
4. **Fair model comparison** — Identical features, split, and metric for all three algorithms.
5. **Strong visual storytelling** — EDA and confusion matrices support written reports and oral presentations.

### Critical limitations (important for honest reporting)

#### 1. Target leakage

The label `HighValue` is computed **directly from `UnitPrice`**, and `UnitPrice` is included as a model feature. The classifier can therefore learn a rule equivalent to: “if price > 1.95, predict high.” That largely explains **near-perfect accuracy** without needing `Quantity` or `Country`. In a real deployment, the target must not be a deterministic function of an input feature available at prediction time unless that feature will always be known and is exactly what you want to threshold.

**Recommendation:** Redefine the target using information *not* in the feature matrix—for example:

- Line total: `Quantity × UnitPrice` with price removed from features
- Customer-level lifetime value decile (aggregate past orders per `CustomerID`)
- Product category tier from `StockCode` / `Description` NLP

#### 2. Feature scale and KNN

KNN is sensitive to feature magnitudes. `UnitPrice` and `Quantity` may dominate distance calculations relative to encoded country integers. **Standardization** (`StandardScaler`) or **feature scaling** would make KNN comparison fairer; Logistic Regression also benefits from scaling though it still achieved 100% here.

#### 3. Unused rich columns

`InvoiceDate`, `StockCode`, `Description`, and `CustomerID` are dropped. A stronger “customer retail prediction” system would use:

- **Recency / frequency / monetary (RFM)** features per customer
- **Seasonality** from dates
- **Product embeddings** from descriptions

#### 4. Sample vs full data

Models train on **15,000** of **~398,000** cleaned rows. Full-data training might change KNN’s error rate slightly and would better represent rare countries.

#### 5. Single metric

Accuracy alone does not capture **false negative cost** (missing a high-value customer) or **false positive cost** (wasting promotions). Future work should report **precision, recall, F1, and ROC-AUC**, and optionally tune classification thresholds.

### Lessons learned

Even when models score 100% on a test set, the data scientist must ask: **“Is this a hard problem, or is the label trivial?”** This project is valuable both for demonstrating technical skill and for illustrating how **leakage** inflates metrics—a core lesson in applied machine learning.

### Suggested future work

| Direction | Description |
|-----------|-------------|
| Better target | Revenue deciles, basket value, or churn/high-LTV customer flags |
| More features | RFM, product categories, time since last purchase |
| Preprocessing | `StandardScaler` in a `Pipeline` with each model |
| Validation | k-fold cross-validation on the full cleaned dataset |
| Advanced models | Random Forest, XGBoost, with hyperparameter tuning |
| Deployment | Save pipeline with `joblib`; batch-score new invoices nightly |

---

## Project Structure

```
Customer Retail Prediction/
│
├── Customer_Retail_Prediction.ipynb   # Full ML pipeline (author: Kanika Sharma)
├── README.md                          # Project documentation (this file)
│
└── (generated after running notebook)
    ├── customer_distribution.png
    ├── confusion_matrices.png
    └── model_comparison.png
```

---

## How to Run

### Option A — Google Colab (as written)

1. Upload `Customer_Retail_Prediction.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Run all cells.
3. When prompted, upload your Online Retail CSV.
4. Review printed metrics and download the three PNG plots from the file browser.

### Option B — Local Jupyter

1. Create a virtual environment and install dependencies (see below).
2. Replace the Colab upload block with:

```python
df = pd.read_csv("path/to/online_retail.csv")
```

3. Open the notebook with Jupyter Lab or VS Code and run all cells.

### Expected runtime

On a 15k sample, training three lightweight models typically completes in **under a minute** on a standard laptop or Colab CPU runtime.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting |
| `scikit-learn` | Encoding, splitting, models, metrics |

Install locally:

```bash
pip install pandas numpy matplotlib scikit-learn
```

**Python version:** 3.8+ recommended.

---

## Conclusion

**Customer Retail Prediction** is a complete, educational machine learning study that classifies online retail transactions as high- or low-value purchases using **Quantity**, **UnitPrice**, and **Country**. **Kanika Sharma** developed the pipeline as a final project, comparing **Logistic Regression**, **Decision Tree**, and **KNN** classifiers with rigorous preprocessing, exploratory graphics, and test-set evaluation.

The experiments achieved **100% test accuracy** for Logistic Regression and Decision Tree and **98.87%** for KNN on the held-out split. These results should be read alongside the discussion of **target definition and feature leakage**: the project succeeds as a demonstration of the ML workflow and model comparison, and it points clearly toward richer features and targets for production-grade customer value modeling.

For questions, extensions, or collaboration related to this work, attribute the implementation to **Kanika Sharma** and refer to `Customer_Retail_Prediction.ipynb` as the source of truth for code and reproduced metrics.

---

*Documentation written for the Customer Retail Prediction repository.*
