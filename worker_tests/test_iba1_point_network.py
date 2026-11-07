import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from iba1_point_network import PointNet, focal_loss, tiled_scores  # noqa: E402


class NetworkTests(unittest.TestCase):
    def test_native_shape_and_finite_output(self):
        net = PointNet(pretrained=False).eval()
        with torch.no_grad():
            output = net(torch.zeros((1, 3, 64, 96)))
        self.assertEqual(output.shape, (1, 1, 64, 96))
        self.assertTrue(torch.isfinite(output).all())

    def test_focal_loss_rewards_correct_center_and_background(self):
        target = torch.zeros((1, 1, 8, 8))
        target[..., 4, 4] = 1
        bad = torch.zeros_like(target)
        good = torch.full_like(target, -5)
        good[..., 4, 4] = 5
        self.assertLess(focal_loss(good, target).item(), focal_loss(bad, target).item())
        self.assertTrue(torch.isfinite(focal_loss(good, torch.zeros_like(target))))

    def test_tiled_inference_covers_small_and_odd_sized_images(self):
        class ConstantNet(torch.nn.Module):
            def forward(self, x):
                return torch.zeros((len(x), 1, x.shape[-2], x.shape[-1]), device=x.device)

        for shape in ((80, 90), (273, 521)):
            scores = tiled_scores(ConstantNet(), np.ones(shape, "float32"), "cpu")
            self.assertEqual(scores.shape, shape)
            np.testing.assert_allclose(scores, .5, atol=1e-6)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
