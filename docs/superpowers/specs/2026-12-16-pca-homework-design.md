# PCA Homework Design

## Intent

Implement both PCA homework subtasks from the supplied assignment pages in `06.PCA`, using the SMLH book's scratch `myPCA` interface and both of its algorithms.

## Goals

- Load and explore the Iris dataset, including a target-colored 3D plot of its first three features.
- Standardize Iris and reduce it to two dimensions with scratch eigenvector PCA, scratch SVD PCA, and scikit-learn PCA.
- Compare the three projections visually and numerically, then explain the result.
- Plot the one-component scikit-learn explained-variance ratio and explain what it means.
- Load Digits, display ten reproducibly selected images in a 2x5 grid, standardize the flattened data, reduce it to two dimensions with scikit-learn PCA, and plot points colored by digit.
- Keep the notebook executable from beginning to end and preserve its generated outputs.

## Scratch PCA Design

Retain the book-facing API `myPCA(n_components=2, method="svd")`, `fit`, `transform`, and `fit_transform`. The `eigen` branch computes a feature covariance matrix and sorts its eigenvectors by descending eigenvalue. The `svd` branch selects the leading right singular vectors. Both branches center their input, expose components and explained-variance ratios, validate inputs, and transform new data with the training mean.

The book pages contain orientation mistakes (`np.corrcoef(X.T)` and NumPy's returned `Vt` are easy to misread) and omit centering inside the class. The implementation keeps the book algorithms while correcting those details so samples remain rows and both methods solve the same PCA problem.

## Approaches

1. **Selected: reusable module plus one complete notebook.** The module makes the book implementation directly testable; the notebook provides every requested plot and conclusion.
2. Notebook-only class: visually compact, but harder to test and reuse.
3. Scikit-learn-only workflow: simpler, but does not satisfy the required scratch eigenvector and SVD implementations.

## Constraints

- Keep all homework deliverables in `06.PCA`.
- Use the built-in scikit-learn Iris and Digits loaders; do not download data.
- Use `StandardScaler` before every PCA comparison requested by the assignment.
- Use fixed random selection for the ten digit images.
- Do not modify unrelated existing work.

## Verification

- Unit tests compare scratch explained variances and projections with scikit-learn, accounting for PCA sign ambiguity.
- An integration test executes every notebook code cell and checks the required exported datasets, shapes, classes, ratios, and narrative sections.
