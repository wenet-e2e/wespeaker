import math
import unittest

import torch

from wespeaker.bin.score_calibration import cllr


class CalibrationLossTest(unittest.TestCase):

    def test_large_wrong_scores_keep_finite_loss_and_gradients(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                target = torch.tensor([-1000.], dtype=dtype, requires_grad=True)
                other = torch.tensor([1000.], dtype=dtype, requires_grad=True)
                loss = cllr(target, other)
                loss.backward()
                torch.testing.assert_close(loss, target.new_tensor(1000 / math.log(2)))
                scale = 0.5 / math.log(2)
                torch.testing.assert_close(target.grad, target.new_tensor([-scale]))
                torch.testing.assert_close(other.grad, other.new_tensor([scale]))

    def test_unequal_group_sizes_keep_equal_class_weight(self):
        target = torch.tensor([0., 1., 2.], dtype=torch.float64)
        other = torch.tensor([-1.], dtype=torch.float64)
        expected = (torch.log1p(torch.exp(-target)).mean() +
                    torch.log1p(torch.exp(other)).mean()) / (2 * math.log(2))
        torch.testing.assert_close(cllr(target, other), expected)
