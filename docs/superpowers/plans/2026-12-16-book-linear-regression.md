# Book Linear Regression Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the notebook's pseudoinverse model with the supplied book's mini-batch gradient-descent implementation.

**Architecture:** Keep the notebook workflow unchanged and replace only the custom regression class plus its validation text. The class keeps the existing `fit`, `predict`, and `score` interface while `fit` executes the book algorithm.

**Tech Stack:** Python, NumPy, pandas, scikit-learn, Jupyter

**Spec:** `docs/superpowers/specs/2026-12-16-book-linear-regression-design.md`

## Global Constraints

- Preserve the existing dataset, preprocessing, sklearn comparison, metrics, and selected-feature workflow.
- Use the supplied book algorithm rather than the pseudoinverse.
- Do not add an alternative optimizer or redesign the homework.

## Review Focus

- The pandas target must be reshaped to a two-dimensional column before concatenation.
- The intercept column must be added in both training and prediction.
- Mini-batches must include the final partial batch.
- Predictions and scores must remain finite on both feature sets.
- The notebook explanation must describe gradient descent instead of the pseudoinverse.

---

### Task 1: Require and implement the book model

**Files:**
- Modify: `4.linear_regression/test_homework_notebook.py`
- Modify: `4.linear_regression/housing_linear_regression.ipynb`

**Interfaces:**
- Consumes: imputed NumPy feature matrices and pandas target series from `evaluate_feature_set`.
- Produces: `LinearRegressionFromScratch.fit(X, y)`, `.predict(X)`, and `.score(X, y)`.

- [ ] Add a structural test for `gradientDescent`, random weights, shuffling, mini-batches, and matrix gradient updates.
- [ ] Run the test and confirm it fails because the notebook still uses `np.linalg.pinv`.
- [ ] Replace the custom class and its explanation with the book implementation.
- [ ] Replace exact coefficient equality with finite-result validation suitable for iterative gradient descent.
- [ ] Execute the notebook and run the structural test; both must pass.
