import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.eval_metrics import (
    classify_sample_slice,
    edit_distance,
    evaluate_segmented,
    norm_edit_dis,
)


class EvalMetricsTests(unittest.TestCase):
    def test_edit_distance_and_norm(self) -> None:
        self.assertEqual(edit_distance("abc", "abc"), 0)
        self.assertEqual(edit_distance("বাংলা", "বাংল"), 1)
        self.assertAlmostEqual(norm_edit_dis("abc", "abc"), 0.0)
        self.assertGreater(norm_edit_dis("ab", "abcd"), 0.0)

    def test_classify_sample_slice(self) -> None:
        self.assertEqual(classify_sample_slice("বাংলা ভাষা সুন্দর"), "clean_bangla")
        self.assertEqual(classify_sample_slice("OptiLect বাংলা OCR"), "mixed_ben_eng")
        self.assertEqual(classify_sample_slice("x = ±√(a² + b²)"), "stem_numeric")
        self.assertEqual(classify_sample_slice("Hello World"), "other")

    def test_evaluate_segmented(self) -> None:
        gts = ["বাংলা", "OptiLect বাংলা", "a² + b² = c²", "Hello"]
        preds = ["বাংলা", "OptiLect বাংলা", "a² + b² = d²", "Hello"]
        res = evaluate_segmented(preds, gts)
        self.assertEqual(res["overall"].count, 4)
        self.assertAlmostEqual(res["overall"].exact_acc, 0.75)
        self.assertAlmostEqual(res["clean_bangla"].exact_acc, 1.0)
        self.assertAlmostEqual(res["mixed_ben_eng"].exact_acc, 1.0)
        self.assertAlmostEqual(res["stem_numeric"].exact_acc, 0.0)


if __name__ == "__main__":
    unittest.main()
