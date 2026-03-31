# LoanTap - Credit Underwriting Analysis using Logistic Regression

## Introduction

LoanTap is a leading fintech company based in India, specializing in flexible and innovative loan products. This project analyzes borrower data to determine creditworthiness and build a **Logistic Regression** model for the Personal Loan segment, optimizing loan disbursal while balancing customer outreach with risk management.

## Objective

Build a logistic regression model to predict whether a borrower will **Fully Pay** or **Charge Off** their loan, and provide actionable insights for the underwriting process.

## Dataset

- **Records:** 396,030 rows × 27 features
- **Target Variable:** `loan_status` (Fully Paid / Charged Off)
- **Class Distribution:** ~80% Fully Paid, ~20% Charged Off (imbalanced)

### Key Features

| Feature | Description |
|---------|-------------|
| loan_amnt | Listed loan amount |
| term | Loan term (36 or 60 months) |
| int_rate | Interest rate |
| grade / sub_grade | LoanTap assigned loan grade |
| annual_inc | Self-reported annual income |
| dti | Debt-to-income ratio |
| revol_bal | Total credit revolving balance |
| home_ownership | Home ownership status |
| verification_status | Income verification status |
| purpose | Loan purpose category |

## Methodology

### 1. Exploratory Data Analysis
- No duplicate records found
- Missing values handled: `emp_title`, `emp_length`, `title`, `revol_util`, `mort_acc`, `pub_rec_bankruptcies`
- Feature engineering: extracted state/zipcode from address, split date fields, converted employment length

### 2. Key EDA Findings
- Strong correlation between `loan_amnt` and `installment` (0.95+)
- Mortgage holders are the majority (~50%)
- Grade 'A' borrowers have ~93.71% full repayment rate
- Top job titles: Teachers & Managers
- Geographical location (zipcode) significantly impacts default risk

### 3. Data Preprocessing
- Null imputation (mode/median/custom values)
- Feature engineering (date splitting, address parsing, binary encoding for pub_rec, mort_acc, pub_rec_bankruptcies)
- One-hot encoding for categorical variables
- MinMax scaling for numerical features
- SMOTE for handling class imbalance

### 4. Modeling
- **Model 1:** Baseline Logistic Regression — low recall for defaulters
- **Model 2:** Improved model — 80% recall for defaulters, but low precision (47%)
- **Regularized Model (Best):** Precision: 89%, Recall: 100%, F1: 94%, Accuracy: 89%
- **Balanced Model (SMOTE):** Precision: 95%, Recall: 79%, F1: 86%, Accuracy: 79%
- **K-Fold Cross Validation:** ~89% accuracy

## Results

| Metric | Regularized Model | Balanced Model (SMOTE) |
|--------|-------------------|------------------------|
| Precision | 89% | 95% |
| Recall | 100% | 79% |
| F1-Score | 94% | 86% |
| Accuracy | 89% | 79% |
| ROC AUC | 72% | — |
| PR AUC | 97.5% | — |

### Most Important Features
- **Zipcode (Address)**, **Annual Income**, **Grade** are the top predictors
- `term`, `revol_bal`, `dti`, `int_rate` also carry high model weights

## Business Recommendations

1. **Optimize Loan Approval Strategy** — Focus on maximizing F1 score and PR-AUC to manage precision-recall trade-off effectively
2. **Model Improvement** — Consider ensemble methods (Random Forest, XGBoost) with hyperparameter tuning
3. **Cross-Validation** — Use stratified k-fold to ensure reliable performance estimates on imbalanced data
4. **Policy Adjustments:**
   - Scrutinize lower-grade loans more rigorously
   - Implement targeted strategies for high-risk zip codes
   - Evaluate small business loans with additional financial health checks

## Tech Stack

- Python (NumPy, Pandas, Matplotlib, Seaborn)
- Scikit-learn (Logistic Regression, MinMaxScaler, StandardScaler)
- Statsmodels (VIF analysis)
- Imbalanced-learn (SMOTE)
- SciPy (Statistical tests)

## Author

Ashok Sanke
