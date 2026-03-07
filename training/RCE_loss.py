import os


loss_dir = "/content/nnUNet/nnunetv2/training/loss_functions"
loss_rce_path = os.path.join(loss_dir, "robust_ce.py")


os.makedirs(loss_dir, exist_ok=True)


robust_ce_code = '''
import torch
import torch.nn as nn
import torch.nn.functional as F

class RobustCrossEntropy(nn.Module):
    """
    Implements Robust CrossEntropy Loss as used in PiCai.
    """
    def __init__(self, weight=None, reduction='mean'):
        """
        :param weight: Optional weight tensor for class balancing.
        :param reduction: 'mean', 'sum', or 'none' for loss aggregation.
        """
        super(RobustCrossEntropy, self).__init__()
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Computes Robust CrossEntropy Loss.
        """
        log_probs = F.log_softmax(inputs, dim=1)
        ce_loss = F.nll_loss(log_probs, targets, weight=self.weight, reduction=self.reduction)
        return ce_loss
'''


with open(loss_rce_path, "w") as f:
    f.write(robust_ce_code)
