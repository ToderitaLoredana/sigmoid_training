import os
import unittest
from pathlib import Path

import matplotlib
import nbformat
import numpy as np

matplotlib.use("Agg", force=True)

NOTEBOOK = Path(__file__).with_name("pca_homework.ipynb")


def execute_notebook():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    namespace = {"__name__": "__main__"}
    previous_directory = Path.cwd()
    os.chdir(NOTEBOOK.parent)
    try:
        for cell in notebook.cells:
            if cell.cell_type == "code":
                exec(compile(cell.source, str(NOTEBOOK), "exec"), namespace)
                if "plt" in namespace:
                    namespace["plt"].show = lambda: None
    finally:
        if "plt" in namespace:
            namespace["plt"].close("all")
        os.chdir(previous_directory)
    return notebook, namespace


class PCAHomeworkNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook, cls.namespace = execute_notebook()

    def test_iris_workflow_creates_three_two_dimensional_projections(self):
        for name in (
            "iris_projection_eigen",
            "iris_projection_svd",
            "iris_projection_sklearn",
        ):
            with self.subTest(name=name):
                self.assertEqual(self.namespace[name].shape, (150, 2))
                self.assertTrue(np.isfinite(self.namespace[name]).all())

    def test_scratch_iris_results_match_sklearn(self):
        expected = self.namespace["iris_pca_sklearn"]
        for name in ("iris_pca_eigen", "iris_pca_svd"):
            with self.subTest(name=name):
                actual = self.namespace[name]
                np.testing.assert_allclose(
                    actual.explained_variance_ratio_,
                    expected.explained_variance_ratio_,
                    rtol=1e-10,
                    atol=1e-12,
                )

    def test_one_component_iris_model_and_ratio_are_available(self):
        projection = self.namespace["iris_one_component"]
        ratio = self.namespace["iris_pca_one"].explained_variance_ratio_

        self.assertEqual(projection.shape, (150, 1))
        self.assertEqual(ratio.shape, (1,))
        self.assertAlmostEqual(float(ratio[0]), 0.72962445, places=7)

    def test_digit_selection_is_reproducible_and_projection_is_complete(self):
        self.assertListEqual(
            self.namespace["digit_indices"].tolist(),
            [154, 1384, 159, 1171, 786, 775, 1251, 169, 361, 1539],
        )
        projection = self.namespace["digits_projection"]
        self.assertEqual(projection.shape, (1797, 2))
        self.assertTrue(np.isfinite(projection).all())

    def test_notebook_contains_both_assignment_subtasks(self):
        headings = "\n".join(
            cell.source
            for cell in self.notebook.cells
            if cell.cell_type == "markdown"
        )
        self.assertIn("Subtask 1 — Iris", headings)
        self.assertIn("Subtask 2 — Digits", headings)
        self.assertIn("Conclusion", headings)

    def test_executed_notebook_contains_all_five_requested_plots(self):
        image_outputs = [
            output
            for cell in self.notebook.cells
            if cell.cell_type == "code"
            for output in cell.get("outputs", [])
            if output.get("output_type") == "display_data"
            and "image/png" in output.get("data", {})
        ]
        self.assertGreaterEqual(len(image_outputs), 5)


if __name__ == "__main__":
    unittest.main()
