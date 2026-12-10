# Loan Default Prediction with Explainable AI

Predicting whether a borrower will default on a loan, explaining every prediction with SHAP, and serving it through a Streamlit app.

## Key results (held-out test set)
- **ROC-AUC: 0.949**
- **Caught 83% of defaulters** (1,178 of 1,418), while flagging only **8% of good borrowers** (400 of 5,064)
- Default class: **precision 0.75, recall 0.83, F1 0.79**
- A naive "always predict repaid" baseline scores 78% accuracy but catches **zero** defaulters, which is why accuracy was not used.

## Data
[Credit Risk Dataset (Kaggle)](https://www.kaggle.com/datasets/laotse/credit-risk-dataset): 32,581 loans, 12 features, **21.8% defaults** (imbalanced).

**Cleaning:**
- Removed 165 duplicate rows and 7 rows with impossible values (age > 100, employment > 60 years)
- Missing values (employment length: 895, interest rate: 3,116) filled with the **median inside the pipeline**, learned from training data only, to avoid data leakage

## Key insights (EDA)
- **Loan grade** is a strong signal: default rises from ~10% (grade A) to ~98% (grade G), with a sharp jump at grade D
- **Affordability matters most:** defaulters borrow ~24% of their income vs ~13% for repayers
- **Renters** default ~4x more than homeowners (~32% vs ~7.5%)
- Borrowers with a **previous default** default ~2x more (~38% vs ~18.5%)
- **Debt consolidation and medical loans** are the riskiest purposes (~27–29%)

## Approach
1. Stratified 80/20 train/test split (keeps the 22% default rate in both sets)
2. Scikit-learn Pipeline: median imputation + scaling for numeric features, one-hot encoding for categorical features
3. Class imbalance handled with `class_weight="balanced"` and XGBoost's `scale_pos_weight` (≈3.6)
4. Models compared with 5-fold stratified cross-validation
5. **Decision threshold tuned** on out-of-fold training predictions with a business rule: maximise recall while keeping precision ≥ 75%. Chosen threshold: **0.46**
6. Final model tested once on the held-out test set

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Baseline (always "repaid") | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.550 | 0.775 | 0.644 | 0.870 |
| Random Forest | 0.900 | 0.741 | 0.813 | 0.931 |
| **XGBoost (final)** | 0.804 | **0.789** | 0.797 | **0.943** |

*(5-fold cross-validation scores at the default 0.5 threshold)*

XGBoost was chosen for the best ROC-AUC and recall: for a lender, missing a defaulter costs more than a false alarm.

## Explainable AI (SHAP)
- **Global:** high loan-to-income ratio and low income push predictions towards default the most; **home ownership is the strongest protective factor**; high interest rates and grades D and worse raise risk.
- **Individual:** every prediction comes with its own explanation. Example: the riskiest test borrower was flagged mainly for low income, a high loan-to-income ratio, a home improvement loan at grade E, and renting.

## Streamlit app
Enter a borrower's details and get their default risk, a high/low risk decision, and the **top 5 reasons** behind it.

```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Limitations
- Loan grade and interest rate partly encode the lender's own risk assessment, so the model builds on it.
- The 0.46 threshold reflects one business rule; a lender with different costs would choose a different one.
- No time information, so changes in borrower behaviour over time are not captured.

## Tech
Python, pandas, scikit-learn (Pipeline, ColumnTransformer, SimpleImputer), XGBoost, SHAP, Streamlit, joblib