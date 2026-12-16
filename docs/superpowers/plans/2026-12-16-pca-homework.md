# PCA Homework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the complete Iris and Digits PCA homework using the SMLH book's eigenvector and SVD implementations.

**Architecture:** A small `pca_from_scratch.py` module provides the book-compatible `myPCA` class, while one Jupyter notebook performs both assignment subtasks and stores plots, results, and conclusions. Unit tests protect the numerical implementation and an integration test executes the notebook as a real user would.

**Tech Stack:** Python, NumPy, pandas, matplotlib, scikit-learn, Jupyter/nbformat, unittest

**Spec:** `docs/superpowers/specs/2026-12-16-pca-homework-design.md`

## Global Constraints

- All homework deliverables live in `06.PCA`.
- Use both scratch methods named `eigen` and `svd`, plus scikit-learn PCA.
- Scale Iris and Digits with `StandardScaler` before PCA.
- Preserve deterministic digit sampling and do not modify unrelated files.

## Review Focus

- Samples must remain rows and features columns in covariance, SVD, and projections.
- `transform` must center with the training mean rather than a new-data mean.
- Eigenvalues/eigenvectors must be sorted consistently before component selection.
- PCA sign ambiguity must not cause false comparison failures.
- Notebook plots must work in a headless test environment.

---

### Task 1: Scratch PCA numerical contract

**Files:**
- Create: `06.PCA/test_pca_from_scratch.py`
- Create: `06.PCA/pca_from_scratch.py`

**Interfaces:**
- Produces: `myPCA(n_components=2, method="svd")`, `.fit(X)`, `.transform(X)`, and `.fit_transform(X)` with `components_`, `explained_variance_`, and `explained_variance_ratio_`.

- [ ] Write tests for eigen/SVD parity with scikit-learn, centering of new data, invalid methods, invalid component counts, and pre-fit transform rejection.
- [ ] Run the tests and confirm failure because `pca_from_scratch.py` does not exist.
- [ ] Implement the minimal book-compatible class with corrected centering and matrix orientation.
- [ ] Run the unit tests and expect all assertions to pass.

### Task 2: Executable homework notebook

**Files:**
- Create: `06.PCA/test_pca_homework_notebook.py`
- Create: `06.PCA/pca_homework.ipynb`

**Interfaces:**
- Consumes: `myPCA` from Task 1.
- Produces: notebook globals `iris_projection_eigen`, `iris_projection_svd`, `iris_projection_sklearn`, `iris_one_component`, `digit_indices`, `digits_projection`, and fitted PCA objects.

- [ ] Write an integration test that executes the notebook and validates required shapes, deterministic digit selection, matching Iris variance ratios, and assignment conclusions.
- [ ] Run the integration test and confirm failure because the notebook does not exist.
- [ ] Build the complete notebook with both subtasks, every requested plot, and concise conclusions.
- [ ] Execute the notebook, save outputs, and rerun unit and integration tests.

### Task 3: Whole-repository verification

**Files:**
- Verify only; no planned file changes.

**Interfaces:**
- Consumes: all homework files from Tasks 1 and 2.
- Produces: fresh verification evidence.

- [ ] Run PCA unit and integration tests together.
- [ ] Run repository unittest discovery and report any unrelated pre-existing failures by name.
- [ ] Inspect `git diff -- 06.PCA docs/superpowers` to confirm scope and absence of accidental edits.
