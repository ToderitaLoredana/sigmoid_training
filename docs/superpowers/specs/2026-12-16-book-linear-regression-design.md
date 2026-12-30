# Book Linear Regression Design

## Intent

Replace the notebook's pseudoinverse-based from-scratch linear regression with the mini-batch gradient-descent implementation shown in the supplied book pages.

## Scope

- Keep the existing Boston Housing loading, correlation analysis, preprocessing, sklearn model, metrics, and feature-set comparison.
- Use the book's algorithm: add an intercept column, join features and target for shuffling, initialize random weights, loop over iterations and batches, update weights with the matrix gradient, and predict with matrix multiplication.
- Retain the notebook class name `LinearRegressionFromScratch` so the rest of the homework remains easy to follow and does not conflict with sklearn's `LinearRegression` import.
- Make only the required shape adaptation so the pandas target becomes the column vector expected by the book implementation.

## Approaches

- **Selected:** Direct book implementation with only naming and target-shape adaptation.
- Rejected: Pseudoinverse/normal equation, because the user explicitly requested the book implementation.
- Rejected: A redesigned or normalized gradient-descent implementation, because the user asked for the book code only.

## Verification

The structural notebook test must detect the book-specific gradient-descent operations. The executed notebook must complete without errors and produce finite predictions and scores for both feature sets.
