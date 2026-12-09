# Customer Churn Prediction

An end-to-end beginner-friendly machine learning project that analyses telecom customer data and predicts which customers are more likely to leave the service (churn). The project uses Python, exploratory data analysis (EDA), feature engineering, and Logistic Regression to turn customer patterns into practical retention insights.

## Business Problem

Customer churn can affect a telecom company's revenue and long-term growth. Identifying customers who may leave gives the business an opportunity to investigate issues and plan retention efforts.

**Main question:** Which telecom customers are more likely to churn, and what customer patterns could the retention team act on?

The target variable is `Churn`:

- `1` — Customer churned (`Yes`)
- `0` — Customer stayed (`No`)

## Dataset

- **Dataset:** IBM Telco Customer Churn
- **Source:** OpenML
- **OpenML dataset ID:** `42178`
- **Records:** 7,043 customer records
- **Target column:** `Churn`

The notebook retrieves the dataset using `fetch_openml(data_id=42178, as_frame=True)` from scikit-learn.

**Dataset note:** The OpenML version used in this project does not contain a `customerID` column. Each row represents a customer record, but predictions cannot be linked to a named or uniquely identifiable customer using this dataset alone.

## Tools and Libraries

- **Python** — Core programming language
- **Pandas** — Data manipulation and analysis
- **NumPy** — Numerical operations
- **Matplotlib** — Data visualisation
- **Scikit-learn** — Preprocessing, model training, and evaluation
- **Jupyter Notebook** — Development and documentation

## Project Workflow

1. **Data loading and inspection** — Load the dataset and examine its dimensions, columns, data types, and sample records.
2. **Data quality checks** — Review missing values and exact duplicate rows.
3. **Data cleaning** — Convert `TotalCharges` to numeric and encode the churn target as a binary variable.
4. **Exploratory Data Analysis (EDA)** — Examine churn distribution and compare churn rates across contract types, tenure, internet services, technical support, and payment methods.
5. **Feature engineering** — Create:
   - `TenureGroup`: new, medium-tenure, and long-tenure customer segments.
   - `NumServices`: count of selected subscribed services.
6. **Train-test split** — Split the data into 80% training and 20% testing data, using stratification to preserve the target distribution.
7. **Preprocessing**:
   - Numerical features: median imputation and standardisation.
   - Categorical features: most-frequent imputation and one-hot encoding.
8. **Baseline comparison** — Build a most-frequent-class baseline.
9. **Model training** — Train a Logistic Regression classifier with balanced class weights.
10. **Evaluation and business interpretation** — Evaluate the model and translate observed patterns into possible retention actions.

## Key Exploratory Findings

The analysis in the notebook highlights the following patterns:

- **Overall churn:** 26.54% of customer records in the dataset are labelled as churned.
- **Contract type:** The churn rate is 42.71% for month-to-month customers, 11.27% for one-year contract customers, and 2.83% for two-year contract customers.
- **Tenure:** Average tenure is 17.98 months for churned customers and 37.57 months for customers who stayed.
- **Technical support:** The observed churn rate is 41.64% among customers without tech support and 15.17% among customers with tech support.
- **Payment method:** The observed churn rate is highest for customers using electronic checks (45.29%).

These are descriptive associations in historical data. They do not establish that any particular factor causes churn.

## Machine Learning Model

The project uses **Logistic Regression**, a classification algorithm suited to a binary target.

A preprocessing pipeline is used to ensure that imputers, scalers, and encoders are fitted on the training data and then applied to the test data. The model uses `class_weight="balanced"` to account for the difference in the number of churned and non-churned records.

A `DummyClassifier` using the most frequent class is included as a baseline for comparison.

## Model Performance

The following scores are from the notebook's 20% held-out test set (1,409 records):

| Metric | Logistic Regression |
|---|---:|
| Accuracy | 0.734 |
| Precision (churn = 1) | 0.499 |
| Recall (churn = 1) | 0.794 |
| F1-score (churn = 1) | 0.613 |
| ROC-AUC | 0.841 |

**Baseline accuracy:** 0.735  
**Baseline churn recall:** 0.000

### What do these results mean?

- The model identifies approximately 79.4% of the actual churn cases in the test set (recall).
- Of the customers predicted as churners, approximately 49.9% actually churned (precision).
- The ROC-AUC score of 0.841 indicates useful ranking ability on this test split.
- Accuracy alone is not sufficient to judge this model: its accuracy is slightly below the majority-class baseline, while its churn recall is substantially higher.

The model is therefore more useful as an initial churn-risk screening exercise than as a fully validated production solution. The precision-recall trade-off and intervention costs should be considered before using predictions operationally.

## Business Recommendations

Based on the patterns observed, a telecom retention team could consider:

- Reviewing the onboarding experience for customers in their early months.
- Investigating service and support issues among customers with higher observed churn.
- Testing suitable renewal or longer-contract offers for month-to-month customers.
- Prioritising a retention review for records assigned higher churn probabilities.

These are recommendations to test, not proven solutions. A controlled campaign or experiment would be needed to measure whether an intervention actually reduces churn.

## Project Limitations

- The analysis uses observational historical data; associations do not prove causation.
- The dataset version used does not include a customer ID, so predictions cannot identify specific customer accounts.
- A random train-test split may not represent future customer behaviour as well as a time-based evaluation.
- The model uses one classification algorithm and one train-test split; cross-validation and further model testing would provide a stronger evaluation.
- The classification threshold and class weighting affect the precision-recall trade-off.
- The model has not been tested in a live retention campaign, so financial impact has not been established.

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

### 2. Install the required libraries

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 4. Open and run the notebook

Open the project `.ipynb` file and run the cells from top to bottom. An internet connection is required when fetching the dataset directly from OpenML. If you have downloaded the dataset separately, you can instead load the CSV using Pandas.

## Repository Structure

```text
customer-churn-prediction/
│
├── customer_churn_prediction.ipynb
└── README.md
```

## Future Improvements

- Apply cross-validation for a more reliable performance estimate.
- Compare Logistic Regression with additional classification algorithms.
- Tune the classification threshold based on retention campaign costs.
- Examine model calibration and explain individual predictions.
- Evaluate the model on newer or time-based customer data.
- Connect predictions to an authorised customer ID table before any real-world retention use.

## Author

**Your Name**

This project was developed as a hands-on exercise in Python, data analysis, and introductory machine learning, with a focus on solving a practical business problem.
