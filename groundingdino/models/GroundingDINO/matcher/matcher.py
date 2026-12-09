import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from ....util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(nn.Module):


    def __init__(
        self,
        cost_class: float = 1,
        cost_bbox: float = 1,
        cost_giou: float = 1,
        cost_class_type: str = "focal_loss_cost",
        alpha: float = 0.25,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_class_type = cost_class_type
        self.alpha = alpha
        self.gamma = gamma

        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0, "all costs cant be 0"
        assert cost_class_type in {
            "ce_cost",
            "focal_loss_cost",
        }, "only support ce loss or focal loss for computing class cost"

    @torch.no_grad()
    def forward(self, outputs, targets):

        bs, num_queries = outputs["pred_logits"].shape[:2]


        if self.cost_class_type == "ce_cost":
            out_prob = (
                outputs["pred_logits"].flatten(0, 1).softmax(-1)
            )
        elif self.cost_class_type == "focal_loss_cost":
            out_prob = (
                outputs["pred_logits"].flatten(0, 1).sigmoid()
            )

        out_bbox = outputs["pred_boxes"].flatten(0, 1)


        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])


        if self.cost_class_type == "ce_cost":


            cost_class = -out_prob[:, tgt_ids]
        elif self.cost_class_type == "focal_loss_cost":
            alpha = self.alpha
            gamma = self.gamma
            neg_cost_class = (1 - alpha) * (out_prob**gamma) * (-(1 - out_prob + 1e-8).log())
            pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
            cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]


        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)


        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))


        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        C = C.view(bs, num_queries, -1).cpu()

        sizes = [len(v["boxes"]) for v in targets]


        C_split = list(C.split(sizes, -1))

        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C_split)]
        return [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
            for i, j in indices
        ]

    @torch.no_grad()
    def subset_cost(self, outputs, targets):


        sizes = [len(v["boxes"]) for v in targets]
        bs = len(targets)

        costs_dict = {}

        for ans_key, pack in outputs.items():
            pred_logits = pack["pred_logits"]
            pred_boxes  = pack["pred_boxes"]


            if self.cost_class_type == "ce_cost":
                out_prob = pred_logits.flatten(0, 1).softmax(-1)
            elif self.cost_class_type == "focal_loss_cost":
                out_prob = pred_logits.flatten(0, 1).sigmoid()
            else:
                raise ValueError(f"Unknown cost_class_type: {self.cost_class_type}")

            out_bbox = pred_boxes.flatten(0, 1)


            tgt_ids  = torch.cat([v["labels"] for v in targets])
            tgt_bbox = torch.cat([v["boxes"]  for v in targets])


            if self.cost_class_type == "ce_cost":
                cost_class = -out_prob[:, tgt_ids]
            else:
                alpha = self.alpha
                gamma = self.gamma

                neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
                pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
                cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]


            cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)


            cost_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox)
            )


            K = pred_logits.shape[1]
            C = (self.cost_bbox * cost_bbox
                + self.cost_class * cost_class
                + self.cost_giou * cost_giou)
            C = C.view(bs, K, -1).cpu()


            per_batch = []


            batched_cost_slices = C.split(sizes, dim=-1)

            for b, c in enumerate(batched_cost_slices):

                c_b = c[b]
                T_b = c_b.shape[1]

                if T_b == 0 or K == 0:

                    entry = {
                        "pred_idx": torch.empty(0, dtype=torch.long),
                        "tgt_idx": torch.empty(0, dtype=torch.long),
                        "cost": torch.empty(0, dtype=torch.float32),
                    }

                    per_batch.append(entry)
                    continue


                i_idx, j_idx = linear_sum_assignment(c_b.numpy())
                i_idx = torch.as_tensor(i_idx, dtype=torch.int64)
                j_idx = torch.as_tensor(j_idx, dtype=torch.int64)


                matched_costs = c_b[i_idx, j_idx].to(torch.float32)

                entry = {
                    "pred_idx": i_idx,
                    "tgt_idx":  j_idx,
                    "cost":     matched_costs,
                }

                per_batch.append(entry)

            costs_dict[ans_key] = per_batch

        return costs_dict
