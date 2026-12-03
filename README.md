# Telco Customer Churn Prediction

Predicting which customers of a telecom company are likely to leave, using the Telco Customer Churn dataset.

This was my first end-to-end machine learning project: data cleaning, exploratory data analysis (EDA), feature engineering, model comparison, and evaluation, using scikit-learn Pipelines.

**Final model:** Logistic Regression (`class_weight='balanced'`)

**Test set performance:** ROC-AUC 0.8459, churn recall 0.80 (precision 0.51).

## Dataset

The data is the Telco Customer Churn dataset (originally an IBM sample dataset), available on Kaggle as **Telco Customer Churn** by BlastChar. The CSV is not included in this repository, so download it from Kaggle and put it next to the notebook.

- 7,043 customers and 21 columns.
- Target: `Churn` (`Yes` / `No`).
- About 26% of customers churned, so the classes are imbalanced.

| Group | Columns |
|---|---|
| Customer | `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Tenure | `tenure` (months as a customer) |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Contract and billing | `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |

## Data cleaning

- `TotalCharges` was stored as text. 11 rows contained a blank string instead of a number (customers with `tenure = 0`, who had not been billed yet). I converted the column with `pd.to_numeric(errors='coerce')` and filled those rows with 0.
- `TotalCharges` is right-skewed, so I applied a log transformation (`log1p`).
- `customerID` was dropped because it is an identifier.
- `gender` was dropped because the churn rates were very similar for female and male customers.

## What I saw in the EDA

Churn rate by group:

| Feature | Churn rate |
|---|---|
| Contract: month-to-month / one year / two year | 42.7% / 11.3% / 2.8% |
| Senior citizen: no / yes | 23.6% / 41.7% |
| Partner: no / yes | 33.0% / 19.7% |
| Dependents: no / yes | 31.3% / 15.5% |

Other observations:

- `tenure` has a U-shaped distribution: many new customers and many long-term customers, with fewer in between.
- `MonthlyCharges` has a large group at the low end (about $20), likely phone-only customers, and a wider spread above that.

## Feature engineering

I created the following features:

- `tenure_cat`: grouped tenure into categories.
- `num_services`: number of add-on services the customer has (online security, backup, device protection, tech support, streaming TV, and streaming movies).
- `auto_pay`: 1 if the payment method is automatic (bank transfer or credit card).
- `alone`: 1 if the customer has neither a partner nor dependents.
- `TotalCharges_log`: log-transformed `TotalCharges`.

The original columns used to create these features were removed from the final feature set where applicable.

**Final features:**

`SeniorCitizen`, `PhoneService`, `MultipleLines`, `InternetService`, `Contract`, `PaperlessBilling`, `MonthlyCharges`, `TotalCharges_log`, `tenure_cat`, `num_services`, `auto_pay`, `alone`.

## Modeling

I used an 80/20 train/test split with `stratify=y` to preserve the target class distribution in both sets.

Preprocessing and classification were combined in scikit-learn Pipelines, so preprocessing steps are fitted on the training data during cross-validation and model training:

- `OneHotEncoder` for categorical features.
- `StandardScaler` for `MonthlyCharges`, `TotalCharges_log`, `num_services`, `auto_pay`, and `alone`.
- A classifier.

Three models were compared using 5-fold cross-validation on the training set:

| Model | ROC-AUC | Recall (churn) | F1 (churn) | Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression (`class_weight='balanced'`) | 0.8474 | 0.8107 | 0.6302 | 0.7474 |
| Random Forest | 0.8096 | 0.4849 | 0.5345 | 0.7760 |
| HistGradientBoosting | 0.8290 | 0.4977 | 0.5539 | 0.7875 |

Accuracy alone is misleading for this imbalanced dataset. Always predicting "No churn" would already achieve around 73% accuracy. The tree-based models achieved higher accuracy, but detected only about half of the customers who actually churned. I selected Logistic Regression based on its stronger ROC-AUC and churn recall. It is also relatively easy to interpret.

## Final results

The selected Logistic Regression model was evaluated on the held-out test set (1,409 customers).

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No churn (0) | 0.91 | 0.72 | 0.81 | 1,035 |
| Churn (1) | 0.51 | 0.80 | 0.62 | 374 |

- **ROC-AUC:** 0.8459
- **Accuracy:** 0.74

The test set was kept separate during model comparison and was used for the final evaluation. The test results are close to the cross-validation results, with no obvious gap suggesting severe overfitting.

## Limitations and possible improvements

- Churn precision is 0.51, meaning that many customers flagged as likely to churn may not actually leave. Class weighting favors recall. Whether this trade-off is appropriate depends on the cost of a retention offer compared with the cost of losing a customer.
- The decision threshold was left at the default 0.5 and was not tuned.
- No hyperparameter tuning was performed; the project compares the selected model configurations using cross-validation.
- The reported test metrics come from one train/test split and therefore have some sampling variability.

## How to run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

1. The CSV (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) is included in this repo so the notebook can be run as is. The original source is the "Telco Customer Churn" dataset by BlastChar on Kaggle.
2. Put the CSV in the same folder as the notebook.
3. Open `Telco_Customer_Churn.ipynb` in Jupyter Notebook or Google Colab.
4. Run all cells.

## Repository contents

- `Telco_Customer_Churn.ipynb`: the full analysis and modeling workflow.
- `README.md`: project overview, methodology, results, and instructions.
