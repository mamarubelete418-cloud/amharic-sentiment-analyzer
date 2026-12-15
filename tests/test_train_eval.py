import os
import tempfile
import unittest

import pandas as pd

from src.train_eval import comment_length_slices, load_local_feedback


class TrainEvalTests(unittest.TestCase):
    def test_requires_real_local_data_for_held_out_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = os.path.join(directory, "missing.csv")
            with self.assertRaisesRegex(FileNotFoundError, "held-out local test set"):
                load_local_feedback(missing_path)

    def test_reports_macro_f1_for_each_nonempty_comment_length_slice(self):
        labels = pd.Series(
            ["positive", "negative", "neutral"],
            index=[10, 11, 12],
        )
        lengths = pd.Series([5, 15, 30], index=labels.index)

        slices = comment_length_slices(
            labels,
            ["positive", "negative", "neutral"],
            lengths,
        )

        self.assertEqual(len(slices), 3)
        self.assertTrue(all(metrics["count"] == 1 for metrics in slices.values()))
        self.assertTrue(all(metrics["macro_f1"] == 1.0 for metrics in slices.values()))


if __name__ == "__main__":
    unittest.main()
