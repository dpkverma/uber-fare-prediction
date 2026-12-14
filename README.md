# Uber Fare Prediction & Customer Behaviour Analysis

An applied data science and machine learning case study on ride-hailing pricing, customer behaviour and operational demand. The project combines exploratory data analysis, statistical inference, A/B testing, supervised learning and descriptive time-series analysis to inform business decisions.

**Author:** [Deepak](https://github.com/dpkverma)  
**Domain:** Mobility and transportation analytics  
**Dataset:** Assignment-provided educational data (not official Uber production data)

[View the complete notebook](notebooks/uber_fare_prediction.ipynb) · [Dataset information](data/README.md) · [Analysis visualizations](images/)

## Business objectives

- Identify fare variability, expensive rides and relationships among pricing factors.
- Evaluate whether upfront fare displays are associated with fewer cancellations.
- Estimate completed-ride fares and assess prediction quality before deployment.
- Compare classification models for tipping behaviour beyond accuracy alone.
- Examine weekly trip patterns to inform preliminary driver staffing decisions.

## Dataset overview

| Dataset | Records | Features |
|---|---:|---:|
| Trip-level ride requests | 6,000 | 21 |
| Daily city trends | 300 | 9 |
| Completed rides used for fare modelling | 5,257 | — |

Five cities: Bangalore, Delhi NCR, Hyderabad, Mumbai and Pune. The data covers approximately two months (May–June 2026).

## Methodology

| Questions | Analysis |
|---|---|
| Q1–Q5 | Central tendency, variance, IQR, skewness, Pearson/Spearman correlation |
| Q6–Q7 | Conditional probability, chi-square independence, confidence intervals |
| Q8 | A/B testing using chi-square and Welch's t-test |
| Q9–Q10 | Linear, Ridge and Lasso regression, five-fold cross-validation, learning curves |
| Q11 | Logistic regression, k-NN, decision tree, stratified validation and confusion matrices |
| Q12 | Daily and weekly trip trends, fare trend and staffing interpretation |

## Key results

| Finding | Observed result |
|---|---|
| Fare variability | Mumbai SD ₹109.45; Hyderabad SD ₹74.48 |
| High-fare observations | 258 completed rides (4.91%) above global IQR threshold |
| Peak-hour surge | 38.14% during peak hours vs. 10.78% during non-peak hours |
| A/B cancellation rates | 14.00% control vs. 10.76% treatment; 23.15% relative reduction |
| A/B statistical evidence | Chi-square p = 0.000138; Welch fare comparison p = 0.332805 |
| Regression limitation | Distance and duration correlation = 0.907; omitted vehicle type is a likely specification limitation |
| Weekly demand | Completed trips increased modestly on weekends in Mumbai and Bangalore |

### A/B test

![Cancellation and average fare comparison](images/q08_ab_test.png)

The upfront fare-display group had fewer cancellations. No statistically significant difference in average completed-trip fares was detected. A phased rollout with monitoring is recommended, conditional on valid experimental assignment and business checks.

### Fare prediction

| Model | Test MAE (INR) | Test RMSE (INR) | Test R² |
|---|---:|---:|---:|
| Mean baseline | 64.92 | 92.60 | -0.0006 |
| Linear regression | 45.97 | 63.26 | 0.5331 |
| Ridge | 45.95 | 63.25 | 0.5331 |
| Lasso | 45.96 | 63.25 | 0.5331 |

![Regression diagnostics](images/q09_regression_diagnostics.png)

Regularization changed coefficients but produced negligible practical improvement. The model is not ready for customer-facing pricing; vehicle category, pre-booking feature availability and future-period validation deserve attention.

### Tipping classification

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.5418 | 0.2394 | 0.5244 | 0.3287 | 0.5686 |
| k-NN | 0.7861 | 0.0000 | 0.0000 | 0.0000 | 0.5808 |
| Decision tree | 0.6492 | 0.2955 | 0.4622 | 0.3605 | 0.5865 |

![Classification confusion matrices](images/q11_confusion_matrices.png)

The k-NN model predicts the majority class at its default threshold. The decision tree offers the highest F1 in the supplied run, but all models show limited discrimination. The notebook uses `fare_amount` for tip prediction and assumes it excludes tips and is available before tipping; this assumption needs verification or the feature should be excluded and the models re-evaluated.

## Repository structure

```text
uber-fare-prediction/
├── data/
│   ├── README.md
│   └── uber_trip_data.xlsx       # Local workbook; ignored by default
├── images/                      # 18 saved analysis figures
├── notebooks/
│   └── uber_fare_prediction.ipynb
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Reproduce the analysis

Python 3.11 is recommended. The notebook includes saved outputs for review on GitHub.

```bash
git clone https://github.com/dpkverma/uber-fare-prediction.git
cd uber-fare-prediction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Obtain the original workbook from the dataset provider and place it at `data/uber_trip_data.xlsx`. Start JupyterLab:

```bash
jupyter lab
```

Open `notebooks/uber_fare_prediction.ipynb`, restart the kernel and run all cells in order. The data-loading cell supports both repository-root and notebook-directory execution.

## Limitations and next steps

- The educational dataset spans about two months; future performance and long-term seasonality remain unverified.
- Actual trip duration is not available before booking. Use estimates for production validation.
- The required fare model omits vehicle type; evaluate it as a feature in future experiments.
- Repeated rider observations cannot be identified; A/B inference depends on valid assignment and independent observations.
- Confirm the timing and definition of all tipping features; tune thresholds using training-validation data.
- Predictions should not be used to reduce service quality or unfairly influence ride allocation.

## Technology stack

Python, Pandas, NumPy, SciPy, Scikit-learn, Matplotlib, Seaborn, OpenPyXL and JupyterLab.

## License and data attribution

The author's original code and documentation are offered under the [MIT License](LICENSE). This does not grant redistribution rights to the assignment-provided dataset or other third-party material. See [data notes](data/README.md).
