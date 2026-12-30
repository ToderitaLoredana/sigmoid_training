"""Execution-level checks for the logistic-regression homework notebook."""

import json
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "logistic_regression.ipynb"


class LogisticRegressionNotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with NOTEBOOK.open(encoding="utf-8") as stream:
            cls.notebook_json = json.load(stream)

        cls.namespace = {}
        for cell in cls.notebook_json["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell.get("source", []))
                exec(compile(source, str(NOTEBOOK), "exec"), cls.namespace)

        cls.markdown = "\n".join(
            "".join(cell.get("source", []))
            for cell in cls.notebook_json["cells"]
            if cell["cell_type"] == "markdown"
        )

    def test_excludes_continuous_target_from_predictors(self):
        self.assertNotIn("MEDV", self.namespace["ALL_FEATURES"])
        self.assertEqual(self.namespace["TARGET"], "price_class")

    def test_selects_features_in_required_correlation_interval(self):
        selected = self.namespace["SELECTED_FEATURES"]
        correlations = self.namespace["target_correlations"]
        self.assertEqual(selected, ["LSTAT", "RM"])
        self.assertTrue(all(0.5 <= abs(correlations[name]) <= 0.8 for name in selected))

    def test_evaluates_both_models_on_both_feature_sets(self):
        results = self.namespace["results"]
        expected_models = {"sklearn LogisticRegression", "book LogisticRegression"}
        self.assertEqual(set(results["model"]), expected_models)
        self.assertEqual(len(results), 4)
        self.assertTrue(results["accuracy"].map(math.isfinite).all())
        self.assertTrue(results["accuracy"].between(0.0, 1.0).all())

    def test_book_model_uses_intercept_weight_and_predicts_binary_classes(self):
        model_class = self.namespace["LogisticRegression"]
        np = self.namespace["np"]
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1])

        model = model_class(learning_rate=0.1, max_iter=5000).fit(X, y)

        self.assertEqual(model.coef_.shape, (2,))
        np.testing.assert_array_equal(model.predict(X), y)
        probabilities = model.predict_proba(X)
        self.assertEqual(probabilities.shape, (4, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_contains_required_explanations(self):
        for phrase in ("Business interpretation", "Model comparison", "0.5", "0.8"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.markdown)


if __name__ == "__main__":
    unittest.main()
