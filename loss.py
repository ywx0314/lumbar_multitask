# Copyright (c) 2024. by Wanxin Yu <yuwanxin@sjtu.edu.cn>
# School of Biomedical Engineering & Med-X Research Institute
# Shanghai Jiao Tong University, Shanghai, China

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegL1Loss(nn.Module):
    """L1 regression loss for lumbar spine landmark detection.
    
    This loss function computes the L1 loss between predicted and target
    regression values for lumbar vertebrae landmark detection tasks.
    """
    
    def __init__(self):
        super(RegL1Loss, self).__init__()

    def _gather_feat(self, feat, ind):
        dim = feat.size(2)
        ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)
        feat = feat.gather(1, ind)
        return feat

    def _tranpose_and_gather_feat(self, feat, ind):
        feat = feat.permute(0, 2, 3, 1).contiguous()
        feat = feat.view(feat.size(0), -1, feat.size(3))
        feat = self._gather_feat(feat, ind)
        return feat

    def forward(self, output: torch.Tensor, ind: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Forward pass of L1 regression loss.
        
        Args:
            output: Model output tensor
            ind: Index tensor for gathering features
            target: Target tensor for loss computation
            
        Returns:
            Computed L1 loss value
        """
        pred = self._tranpose_and_gather_feat(output, ind)
        loss = F.l1_loss(pred, target, reduction='mean')
        return loss

class FocalLoss(nn.Module):
    """Focal loss for lumbar spine heatmap prediction.
    
    This loss function addresses the class imbalance problem in heatmap
    prediction for lumbar vertebrae by focusing on hard examples.
    """
    
    def __init__(self):
        super(FocalLoss, self).__init__()

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Forward pass of focal loss.
        
        Args:
            pred: Predicted heatmap tensor
            gt: Ground truth heatmap tensor
            
        Returns:
            Computed focal loss value
        """
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()
        neg_weights = torch.pow(1 - gt, 4)

        loss = 0
        pred = pred.clamp(min=1e-6, max=1 - 1e-6)
        pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
        neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds

        num_pos = pos_inds.float().sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum()

        loss = loss - (pos_loss + neg_loss) / num_pos
        return loss

