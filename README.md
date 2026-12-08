# Return Risk Alert / Management using ML and Data Visualization

## Project overview

This capstone predicts which e-commerce orders are likely to be returned,
highlights risky orders, and presents management actions through a Streamlit
dashboard.

## Syllabus scope

The implementation uses only the default AICW syllabus technologies:
Python, NumPy, pandas, Matplotlib, Seaborn, Plotly, scikit-learn, Streamlit,
Git/GitHub, and Jupyter. The model set is Logistic Regression, Decision Tree,
and Random Forest. Model persistence uses Python's built-in
`pickle` because `joblib` is not listed in the syllabus.

## Project structure

```text
.
├── app.py
├── data/
│   └── orders.csv
├── models/
│   └── return_risk_model.pkl
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── screenshots/
│   ├── overview.png
│   ├── risk-alerts.png
│   ├── insights.png
│   └── new-order-prediction.png
├── src/
├── tests/
│   └── test_project.py
├── requirements.txt
├── README.md
└── VIVA_CHEAT_SHEET.md
```

## Setup and run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard creates the synthetic CSV and trains/saves the selected model
locally on first launch if either artifact is missing.

## Dashboard pages

- **Overview:** order and return KPIs, high-risk count, estimated order value
  at risk, and monthly return-rate trend.
- **Risk Alerts:** filter by product category, payment method, and risk band;
  inspect probability bars, top positive model drivers, and management actions;
  download the filtered rows as CSV.
- **Insights:** interactive return-rate charts and correlation heatmap with a
  business takeaway below each chart.
- **Predict a New Order:** enter order-time details to get a probability,
  risk band, model reasons, and suggested action.

The dashboard uses Streamlit for the syllabus-approved Python app runtime and
its interactive controls, with a custom HTML/CSS layer for the visual design.
Model comparison remains in the modeling notebook and README results; it is
not a manager-facing dashboard page.

Use the sidebar sliders to adjust the low-risk upper bound and the high-risk
cutoff. Low is below the first threshold, Medium includes both threshold
values, and High is above the second threshold. The default cutoffs are 30%
and 60%.

## Data generation

The project creates 8,000 synthetic orders using NumPy's random generator with
seed `42`; run `python src/data.py` to regenerate `data/orders.csv`. The
customer, category, price, payment, discount, delivery, rating, and city
attributes are sampled from plausible distributions. Return outcomes are
sampled from a logistic probability model: fashion, COD, discounts of at least
25%, slower delivery, a customer's historical return rate, low ratings,
size/variant issues, and Tier 3 cities increase the probability. Customer
history describes prior orders only; `is_returned` is the outcome for the
current order and is never intended as a model input.

## Data dictionary

| Column | Meaning |
|---|---|
| `order_id` | Unique identifier for this order |
| `order_date` | Date the order was placed |
| `customer_id` | Synthetic customer identifier |
| `product_category` | Product category |
| `product_price` | Unit price in synthetic currency units |
| `discount_pct` | Discount percentage applied to the order |
| `quantity` | Number of units ordered |
| `payment_method` | COD, UPI, or Card |
| `delivery_days` | Days from order to delivery |
| `customer_past_orders` | Number of orders before this order |
| `customer_past_returns` | Number of prior orders returned |
| `product_rating` | Product rating from 2.5 to 5.0 |
| `size_or_variant_issue_flag` | Synthetic indicator of a size/variant concern |
| `city_tier` | Customer city tier (Tier 1, Tier 2, or Tier 3) |
| `seller_id` | Synthetic seller identifier |
| `is_returned` | Current-order target (1 = returned, 0 = not returned) |

`src/data.py` also reports missing-value counts and duplicate order/row counts
when the dataset is generated. These checks are expected to be zero for this
synthetic dataset.

## Approach and results

Features are derived from information available at order time:
`customer_return_rate`, `high_discount_flag` (discount at least 25%), and
`slow_delivery_flag` (delivery over 5 days). Order ID, customer ID, seller ID,
order date, and the current order's `is_returned` target are excluded. Numeric
inputs are standardized and categorical inputs are one-hot encoded. Data is
split stratified 80/20 using seed `42`.

EDA found higher synthetic return rates for Fashion (34.3%), COD (34.7%),
discounts over 40% (39.5%), 11-day deliveries (55.3%), Tier 3 cities (31.1%),
and customers with over 40% past returns (40.8%). These are generated-data
patterns and should not be treated as real-world estimates.

Logistic Regression, Decision Tree, and Random Forest are trained with
`class_weight="balanced"`. The test-set comparison below is from the generated
8,000-order dataset; the highest-F1 model is selected, using ROC-AUC as a
tie-breaker:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (selected) | 0.641 | 0.409 | 0.618 | 0.492 | 0.679 |
| Decision Tree | 0.606 | 0.373 | 0.587 | 0.456 | 0.595 |
| Random Forest | 0.652 | 0.404 | 0.498 | 0.446 | 0.649 |

Logistic Regression is selected because it has the highest F1 and ROC-AUC on
this holdout. Its 0.618 recall catches about 62% of returned orders, while
0.409 precision means some flagged orders will not be returned; managers
should use alerts to prioritize review, not as certainty. The selected
preprocessing-and-model pipeline is saved with Python `pickle` to
`models/return_risk_model.pkl`.

## Validation

Run the automated sanity tests with:

```bash
python -m unittest discover -s tests -v
```

The tests cover repeatable data generation, missing/duplicate checks, feature
leakage exclusions, risk-band boundaries, and a fresh stratified training run.
All model metrics are checked to be valid and the best ROC-AUC must exceed
0.55. A browser smoke test also exercised each dashboard page, including a
new-order prediction.

## Screenshots

Screenshots below were captured from the running local dashboard.

### Overview

![Overview dashboard](screenshots/overview.png)

### Risk Alerts

![Risk alerts dashboard](screenshots/risk-alerts.png)

### Insights

![Interactive insights dashboard](screenshots/insights.png)

### Predict a New Order

![New order prediction form and result](screenshots/new-order-prediction.png)

## Figures for the Project Report

The following project-specific figures are provided as PNG files in
`screenshots/`:

1. [E-commerce return process](screenshots/figure_01_ecommerce_return_process.png)
2. [Proposed ML system architecture](screenshots/figure_02_proposed_ml_system_architecture.png)
3. [Data Flow Diagram](screenshots/figure_03_data_flow_diagram.png)
4. [Machine-learning workflow](screenshots/figure_04_machine_learning_workflow.png)
5. [Return-risk prediction dashboard](screenshots/figure_05_return_risk_prediction_dashboard.png)
6. [Model evaluation and confusion matrix](screenshots/figure_06_model_evaluation_confusion_matrix.png)

## Appendix A – Proposed Project Folder Structure

![Appendix A: Proposed project folder structure](screenshots/appendix_a_project_folder_structure.png)
