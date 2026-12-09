import torch
import torch.nn as nn

from ....util.box_ops import generalized_box_iou


class FocalLossCost(nn.Module):
    def __init__(
        self, alpha: float = 0.25, gamma: float = 2.0, weight: float = 1.0, eps: float = 1e-8
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.eps = eps

    def forward(self, pred_logits, gt_labels):

        alpha = self.alpha
        gamma = self.gamma
        eps = self.eps
        out_prob = pred_logits.sigmoid()
        neg_cost_class = (1 - alpha) * (out_prob**gamma) * (-(1 - out_prob + eps).log())
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + eps).log())
        cost_class = pos_cost_class[:, gt_labels] - neg_cost_class[:, gt_labels]
        return cost_class * self.weight


class CrossEntropyCost(nn.Module):
    def __init__(
        self,
        weight: float = 1.0,
    ):
        super().__init__()
        self.weight = weight

    def forward(self, pred_logits, gt_labels):


        out_prob = pred_logits.softmax(-1)
        cost_class = -out_prob[:, gt_labels]
        return cost_class * self.weight


class GIoUCost(nn.Module):
    def __init__(
        self,
        weight: float = 1.0,
    ):
        super().__init__()
        self.weight = weight

    def forward(self, pred_bboxes, gt_bboxes):

        cost_giou = -generalized_box_iou(pred_bboxes, gt_bboxes)
        return cost_giou * self.weight


class L1Cost(nn.Module):
    def __init__(
        self,
        weight: float = 1.0,
    ):
        super().__init__()
        self.weight = weight

    def forward(self, pred_bboxes, gt_bboxes):

        cost_bbox = torch.cdist(pred_bboxes, gt_bboxes, p=1)
        return cost_bbox * self.weight
