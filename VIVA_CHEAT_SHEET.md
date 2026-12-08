# Return Risk Capstone — Viva Cheat Sheet

## What does the project do?

It estimates the chance that an e-commerce order will be returned, ranks
orders for attention, and gives managers practical steps to reduce avoidable
returns. The dataset is synthetic (8,000 orders, random seed 42), so results
demonstrate the workflow and are not a claim about a real retailer.

## Algorithms in simple words

- **Logistic Regression:** estimates the probability of a yes/no outcome from
  weighted input features. It is the selected model because it had the best
  F1 and ROC-AUC on this project's held-out test data.
- **Decision Tree:** asks a sequence of if/then questions about the order and
  predicts from the resulting branch.
- **Random Forest:** combines many decision trees and averages their votes,
  which can capture more patterns but is less easy to explain than one tree.

## Metrics

- **Accuracy:** fraction of all predictions that were correct.
- **Precision:** among orders flagged as returns, the fraction that were
  actually returned. Higher precision means fewer false alarms.
- **Recall:** among orders that were returned, the fraction the model caught.
  Higher recall means fewer missed returns.
- **F1:** one score that balances precision and recall; used to rank models.
- **Confusion matrix:** counts correct and incorrect predictions for each
  actual class, showing false alarms and missed returns.
- **ROC-AUC:** measures how well the model ranks returned orders above
  non-returned orders across possible cutoffs. 0.5 is random ranking; 1.0 is
  perfect ranking.

## Important modeling choices

- A **stratified 80/20 train/test split** preserves roughly the same returned /
  not-returned ratio in both sets.
- **Class weights** make mistakes on the less common returned class count more
  during training.
- Numeric columns are standardized; category text is one-hot encoded.
- Order/customer/seller IDs, order date, and the current `is_returned` target
  are not model features. Past customer returns refer only to earlier orders.
  This prevents target leakage.
- The model outputs a probability. The dashboard buckets it using editable
  thresholds: Low below 30%, Medium from 30% through 60%, and High above 60%
  by default.
- Logistic coefficients show how features move the estimated score, not proof
  that a feature causes returns. Per-order reasons are positive model
  contributions grouped into readable business cues.

## Results to remember

The selected Logistic Regression achieved **0.641 accuracy, 0.409 precision,
0.618 recall, 0.492 F1, and 0.679 ROC-AUC** on the 1,600-order test set.
Recall means it caught about 62% of returned test orders; its lower precision
means alerts need human review.

## Manager actions

High-risk COD: confirm by phone. High-risk fashion/variant concerns: send a
size guide and offer an exchange. Other high-risk orders: quality-check before
dispatch and consider an exchange. Medium-risk orders get targeted
confirmation or information; low-risk orders follow standard fulfillment.

## Likely viva question

**Why is the model useful if some alerts are false alarms?** It prioritizes
which orders a manager should review first. Thresholds can be adjusted to
trade off how many risky orders are caught against the number of unnecessary
follow-ups.
