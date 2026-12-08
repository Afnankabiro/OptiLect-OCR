import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    from models.replk_dbnet import DBNetRepLK, RepLKConv
    from train.det_losses import DeepSupervisionDetLoss

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class RepLKDBNetTests(unittest.TestCase):
    def test_forward_aux_loss_and_reparam_parity(self) -> None:
        model = DBNetRepLK(inner_c=96, pretrained_backbone=False, deep_supervision=True).eval()
        x = torch.randn(1, 3, 256, 256)
        target = torch.randint(0, 2, (1, 1, 256, 256)).float()

        prob, aux = model(x, return_aux=True)
        self.assertEqual(tuple(prob.shape), (1, 1, 256, 256))
        self.assertEqual(len(aux), 3)
        for a in aux:
            self.assertEqual(tuple(a.shape), (1, 1, 256, 256))

        loss_fn = DeepSupervisionDetLoss()
        loss = loss_fn((prob, aux), target)
        self.assertGreater(float(loss.item()), 0.0)

        with torch.no_grad():
            ref = model(x, return_aux=False)
            exported = model.prepare_for_export()
            self.assertIsNone(exported.aux_heads)
            for mod in exported.modules():
                if isinstance(mod, RepLKConv):
                    self.assertIsNotNone(mod.fused_conv)
            fused_out = exported(x)
            self.assertLess(float((ref - fused_out).abs().max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
