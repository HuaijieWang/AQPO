import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from ....util.box_ops import box_cxcywh_to_xyxy
from .match_cost import FocalLossCost, GIoUCost, L1Cost


class HungarianMatcher(nn.Module):


    def __init__(
        self,
        cost_class: nn.Module = FocalLossCost(
            alpha=0.25,
            gamma=2.0,
            weight=2.0,
            eps=1e-8,
        ),
        cost_bbox: nn.Module = L1Cost(weight=5.0),
        cost_giou: nn.Module = GIoUCost(weight=2.0),
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @torch.no_grad()
    def forward(
        self,
        pred_logits,
        pred_bboxes,
        gt_labels_list,
        gt_bboxes_list,
    ):

        bs, num_queries, _ = pred_logits.size()


        pred_logits = pred_logits.flatten(0, 1)
        pred_bboxes = pred_bboxes.flatten(0, 1)


        gt_labels = torch.cat(gt_labels_list)
        gt_bboxes = torch.cat(gt_bboxes_list)


        cls_cost = self.cost_class(pred_logits, gt_labels)


        bbox_cost = self.cost_bbox(pred_bboxes, gt_bboxes)


        pred_bboxes = box_cxcywh_to_xyxy(pred_bboxes)
        gt_bboxes = box_cxcywh_to_xyxy(gt_bboxes)
        giou_cost = self.cost_giou(pred_bboxes, gt_bboxes)


        C = cls_cost + bbox_cost + giou_cost
        C = C.view(bs, num_queries, -1).cpu()

        sizes = [len(gt_boxes) for gt_boxes in gt_bboxes_list]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        return [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
            for i, j in indices
        ]
