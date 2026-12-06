"""Structural checks for the linear-regression homework notebook."""

import json
import unittest
from pathlib import Path


NOTEBOOK = Path(__file__).with_name("housing_linear_regression.ipynb")


class HomeworkNotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.code = "\n".join(
            "".join(cell.get("source", []))
            for cell in cls.notebook["cells"]
            if cell["cell_type"] == "code"
        )
        cls.markdown = "\n".join(
            "".join(cell.get("source", []))
            for cell in cls.notebook["cells"]
            if cell["cell_type"] == "markdown"
        )

    def test_contains_complete_modeling_workflow(self):
        required_code = (
            "train_test_split",
            "LinearRegression",
            "class LinearRegressionFromScratch",
            ".score(",
            "SELECTED_FEATURES",
            "SimpleImputer",
        )
        for item in required_code:
            with self.subTest(item=item):
                self.assertIn(item, self.code)

    def test_contains_explanations_and_comparison(self):
        for phrase in ("Business interpretation", "Model comparison", "0.5", "0.8"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.markdown)


if __name__ == "__main__":
    unittest.main()
