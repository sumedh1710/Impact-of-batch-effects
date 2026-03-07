
import os

loss_dir = "/content/nnUNet/nnunetv2/training/loss_functions"
loss_path = os.path.join(loss_dir, "focal_loss.py")

os.makedirs(loss_dir, exist_ok=True)

focal_loss_code = '''
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Implements Focal Loss for handling class imbalance.
    """
    def __init__(self, alpha=0.95, gamma=2.0, reduction='mean', apply_nonlin=nn.Softmax(dim=1)):
        """
        :param alpha: Class weight tensor (list or tensor). If None, equal weights are used.
        :param gamma: Focusing parameter γ (higher values focus on misclassified examples).
        :param reduction: How to reduce the loss: 'mean', 'sum', or 'none'.
        :param apply_nonlin: Non-linearity applied before computing loss (default: Softmax for multi-class).
        """
        super(FocalLoss, self).__init__()
        self.alpha = torch.tensor(alpha, dtype=torch.float32)
        self.gamma = gamma
        self.reduction = reduction
        self.apply_nonlin = apply_nonlin

    def forward(self, inputs, targets):
        """
        Computes the Focal Loss.
        :param inputs: Predicted logits from the model (shape: [batch, num_classes, ...]).
        :param targets: Ground-truth labels (shape: [batch, ...]).
        :return: Focal loss value.
        """
        if self.apply_nonlin is not None:
            inputs = self.apply_nonlin(inputs)

        num_classes = inputs.shape[1]
        targets = targets.long().squeeze(1)
        alpha = self.alpha.to(inputs.device)

        log_probs = F.log_softmax(inputs, dim=1)
        ce_loss = F.nll_loss(log_probs, targets, reduction="none")

        probs = torch.exp(log_probs)
        focal_weight = (1 - probs) ** self.gamma
        alpha_t = alpha[targets]

        focal_loss = alpha_t * focal_weight.gather(1, targets.unsqueeze(1)).squeeze(1) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
'''

with open(loss_path, "w") as f:
    f.write(focal_loss_code)
