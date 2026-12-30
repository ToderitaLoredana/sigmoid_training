# Logistic Regression Homework Design

## Intent

Create the requested chapter-five homework in `5.logistic_regression` by reusing the Boston Housing dataset from `4.linear_regression` and presenting a complete, readable classification workflow in one Jupyter notebook.

## Goals

- Derive a balanced binary class from continuous `MEDV`: `1` when `MEDV` is at least the dataset median and `0` otherwise.
- Exclude `MEDV` from predictors to prevent target leakage.
- Study predictor correlations with the class and explain the strongest relationships from a housing-market perspective.
- Compare scikit-learn `LogisticRegression` with the `LogisticRegression` implementation supplied in the SMLH book.
- Train and evaluate both implementations on all predictors and on predictors whose absolute class correlation is between 0.5 and 0.8.
- Use `train_test_split` and report `accuracy_score` on held-out test data.

## Constraints

- Keep the deliverable in `5.logistic_regression`.
- Reuse `4.linear_regression/HousingData.csv` without modifying it.
- Learn imputation and scaling parameters from training data only.
- Use the same split and preprocessing for both implementations in each comparison.

## Approaches

1. **Median binary target (selected):** balanced, deterministic, and appropriate for binary logistic regression.
2. Fixed price threshold: easier to explain in currency, but arbitrary and potentially imbalanced.
3. Multi-class price bands: richer target, but requires multinomial from-scratch regression and exceeds the assignment's introductory scope.

## Non-goals

- Claiming causal relationships from correlations.
- Optimizing hyperparameters or replacing the required single train/test split with cross-validation.
- Using `MEDV` as an input feature.

