# Bank Customer Churn Prediction

An end-to-end machine learning project that predicts how likely a bank customer
is to leave, from their profile and account details, served through a Flask web app.

![Home page](images/home.png)

## Business problem

Keeping an existing customer is cheaper than acquiring a new one. If a bank can
identify customers who are likely to leave, it can contact them early with
retention offers. This project builds a model that estimates each customer's
probability of churning, so high-risk customers can be prioritised.

## Dataset

- [Churn Modelling dataset](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) (Kaggle): 10,000 customers
  of a European bank, 14 columns
- Target: `Exited` (1 = left the bank, 0 = stayed)
- About 20% of customers churned, so the classes are imbalanced

## Data cleaning

The data had no missing values or duplicates. Key decisions:

- **Dropped** `RowNumber`, `CustomerId` and `Surname`: identifiers with no
  predictive value (Surname has 2,932 unique values)
- **Kept all outliers**: they are realistic values, not errors. The 15
  low credit-score outliers all churned, so removing them would remove signal
- **Kept zero balances** (36% of customers): they behave like a real customer
  group, not missing data. None occur in Germany
- **Noted limitations**: 59 customers have an estimated salary below 1,000,
  which the dataset does not explain

## Key insights from EDA

1. **Age is the strongest single driver.** Churn rises from 7.5% (ages 18–30)
   to 56.2% (ages 51–60).
2. **Inactivity multiplies age risk.** Inactive customers aged 51–60 churned at
   85.7%, compared with 34.7% for active customers of the same age.
3. **Number of products has a non-linear effect.** Customers with 2 products churn
   least (7.6%); those with 3 or 4 products churn at 82.7% and 100%.
4. **Germany has double the churn** of France and Spain (32.4% vs about 16–17%).
5. **Women churn more than men** in every country (about 8–10 points higher).
6. **Customers holding a balance churn more.** Part of this gap is due to Germany
   (where every customer has a balance), but a 4–6 point gap remains within
   France and Spain.
7. **Credit score, tenure, salary and credit card ownership** show little effect.

## Modelling

- Stratified 80/20 train/test split; preprocessing fitted on training data only
- Six classifiers compared, each tuned with `GridSearchCV` (3-fold, ROC-AUC):
  Logistic Regression, Random Forest, Gradient Boosting, AdaBoost, XGBoost, CatBoost
- **Main metric: ROC-AUC**, because accuracy is misleading on imbalanced data
  (predicting "stay" for everyone already scores about 80%)

### Results

| Model | ROC-AUC |
|---|---|
| **Gradient Boosting (selected)** | **0.869** |
| XGBoost | 0.869 |
| CatBoost | 0.869 |
| Random Forest | 0.860 |
| AdaBoost | 0.850 |
| Logistic Regression | 0.775 |

Tree-based models outperformed Logistic Regression, as the EDA suggested:
several key patterns are non-linear (age, number of products) or depend on
combinations of features (age × activity).

### Choosing a decision threshold

At the default 0.50 threshold, the model caught only about half of the customers
who left (recall 0.49). Since missing a churner is the costly mistake for a bank,
the threshold was lowered to **0.30**:

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.50 | 0.78 | 0.49 | 0.61 |
| **0.30** | **0.63** | **0.63** | **0.63** |

At 0.30, the model catches about two in three customers who leave. Class weighting
was also tested and produced a similar precision/recall trade-off.

## Web app

Enter a customer's details to get their churn probability, a risk level and
a stay/leave prediction.

![Prediction page](images/prediction.png)

## Project structure

```
├── app.py                          # Flask web app
├── templates/                      # HTML pages
├── notebook/
│   ├── 01_churn_cleaning_eda.ipynb
│   ├── 02_churn_model_training.ipynb
│   └── data/ChurnModel.csv
├── src/
│   ├── components/
│   │   ├── data_ingestion.py       # reads data, stratified train/test split
│   │   ├── data_transformation.py  # drops IDs, scaling, one-hot encoding
│   │   └── model_trainer.py        # tunes models, selects best by ROC-AUC
│   ├── pipeline/
│   │   └── predict_pipeline.py     # loads model, predicts for new customers
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
├── artifacts/                      # saved model.pkl and preprocessor.pkl
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/rashmika-jayathilaka/bank-customer-churn-prediction.git
cd bank-customer-churn-prediction
python -m venv venv
venv\Scripts\activate        # on Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

# Optional: retrain the model (the trained model is already included)
python -m src.components.data_ingestion

# Start the web app
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

## Limitations

- The decision threshold was chosen using the test set, so its scores are
  slightly optimistic; a separate validation set would be more rigorous.
- The 3- and 4-product groups are small (266 and 60 customers), so their churn
  rates are less certain.
- The dataset does not explain some patterns, such as the absence of zero-balance
  customers in Germany or the very low estimated salaries.
- The data comes from one bank at one point in time; results may not generalise.

## Tools

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, CatBoost, Flask

## Acknowledgements

The project structure follows Krish Naik's end-to-end machine learning project
tutorial. I adapted it from a regression problem to a classification problem,
and added stratified splitting, imbalance handling, ROC-AUC-based model
selection, threshold tuning and a redesigned web interface.