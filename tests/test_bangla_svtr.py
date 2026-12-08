import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    from models.bangla_svtr import BanglaSVTR, RepDWConv

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class BanglaSVTRTests(unittest.TestCase):
    def test_forward_and_reparam_parity(self) -> None:
        model = BanglaSVTR(num_classes=210, input_height=48, use_nrtr=True).eval()
        x = torch.randn(2, 3, 48, 320)
        tgt = torch.randint(0, 210, (2, 12))

        ctc, nrtr = model(x, nrtr_targets=tgt)
        self.assertEqual(tuple(ctc.shape), (2, 80, 210))
        self.assertEqual(tuple(nrtr.shape), (2, 12, 213))

        with torch.no_grad():
            ref = model(x)
            exported = model.prepare_for_export()
            self.assertIsNone(exported.nrtr_head)
            for mod in exported.modules():
                if isinstance(mod, RepDWConv):
                    self.assertIsNotNone(mod.fused_conv)
            fused_out = exported(x)
            self.assertLess(float((ref - fused_out).abs().max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
