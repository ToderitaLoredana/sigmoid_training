# Logistic Regression Homework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a complete logistic-regression homework notebook using the previous task's Boston Housing data.

**Architecture:** The notebook loads the unchanged CSV from `4.linear_regression`, derives a median-based binary target, and uses leakage-safe train-only preprocessing. A shared evaluation function trains scikit-learn and the SMLH book model on identical full and correlation-selected feature sets and returns a comparison table.

**Tech Stack:** Python, Jupyter, pandas, NumPy, matplotlib, seaborn, scikit-learn, unittest

**Spec:** `docs/superpowers/specs/2026-12-05-logistic-regression-homework-design.md`

## Global Constraints

- All deliverable files live in `5.logistic_regression`.
- `MEDV` defines the class but is never a predictor.
- Selected predictors satisfy inclusive absolute correlation bounds 0.5 and 0.8.
- Both model implementations use identical train/test rows and transformed features.

## Review Focus

- Missing predictor values must not break training; the integration test executes the real CSV workflow.
- Target leakage must be rejected; the test asserts `MEDV` is absent from `ALL_FEATURES`.
- From-scratch probabilities must remain finite; notebook assertions check their range and finiteness.
- Both feature sets must be evaluated; the test checks all four expected result rows.
- Results must be reproducible; fixed split and model seeds are asserted by full notebook execution.

---

### Task 1: Executable notebook contract

**Files:**
- Create: `5.logistic_regression/test_logistic_regression_notebook.py`
- Test: `5.logistic_regression/test_logistic_regression_notebook.py`

**Interfaces:**
- Consumes: `5.logistic_regression/logistic_regression.ipynb`
- Produces: an integration test that executes the notebook and validates its exported variables

- [ ] Write a failing test that loads and executes the notebook, then checks leakage prevention, selected features, model names, result rows, finite accuracy, and required narrative sections.
- [ ] Run `.venv/bin/python 5.logistic_regression/test_logistic_regression_notebook.py -v`; expect failure because the notebook does not exist.

### Task 2: Logistic-regression notebook

**Files:**
- Create: `5.logistic_regression/logistic_regression.ipynb`
- Test: `5.logistic_regression/test_logistic_regression_notebook.py`

**Interfaces:**
- Produces: the SMLH book class `LogisticRegression` with `.fit`, `.predict_proba`, `.predict`, and `evaluate_feature_set`; notebook globals `ALL_FEATURES`, `SELECTED_FEATURES`, and `results`

- [ ] Implement the minimal complete notebook: data load, class mapping, correlations, interpretation, SMLH book model, shared preprocessing/evaluation, results, and interpretation.
- [ ] Run the notebook integration test; expect all assertions to pass.
- [ ] Execute the notebook through its code cells and save the resulting outputs into the notebook.
- [ ] Re-run the integration test and the repository's full unittest discovery; expect zero failures.

