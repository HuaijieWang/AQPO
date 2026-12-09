from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_criterion import box_cxcywh_to_xyxy, generalized_box_iou
from .base_criterion import get_world_size, is_dist_avail_and_initialized


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2):

    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes


class SetCriterion(nn.Module):


    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        losses: List[str] = ["class", "boxes"],
        eos_coef: float = 0.1,
        loss_class_type: str = "focal_loss",
        alpha: float = 0.25,
        gamma: float = 2.0,
    ):

        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.alpha = alpha
        self.gamma = gamma
        self.eos_coef = eos_coef
        self.loss_class_type = loss_class_type


        assert loss_class_type in [
            "ce_loss",
            "focal_loss",
        ], "only support ce loss and focal loss for computing classification loss"

        if self.loss_class_type == "ce_loss":
            empty_weight = torch.ones(self.num_classes + 1)
            empty_weight[-1] = eos_coef
            self.register_buffer("empty_weight", empty_weight)


    def loss_labels(self, outputs, targets, indices, num_boxes):

        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"]


        idx = self._get_src_permutation_idx(indices)

        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device,
        )

        target_classes[idx] = target_classes_o


        if self.loss_class_type == "ce_loss":
            loss_class = F.cross_entropy(
                src_logits.transpose(1, 2), target_classes, self.empty_weight
            )
        elif self.loss_class_type == "focal_loss":


            target_classes_onehot = torch.zeros(
                [src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
                dtype=src_logits.dtype,
                layout=src_logits.layout,
                device=src_logits.device,
            )


            target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

            target_classes_onehot = target_classes_onehot[:, :, :-1]
            loss_class = (
                sigmoid_focal_loss(
                    src_logits,
                    target_classes_onehot,
                    num_boxes=num_boxes,
                    alpha=self.alpha,
                    gamma=self.gamma,
                )
                * src_logits.shape[1]
            )


        losses = {"loss_class": loss_class}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):

        assert "pred_boxes" in outputs


        idx = self._get_src_permutation_idx(indices)


        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")

        losses = {}
        losses["loss_bbox"] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(
            generalized_box_iou(
                box_cxcywh_to_xyxy(src_boxes),
                box_cxcywh_to_xyxy(target_boxes),
            )
        )
        losses["loss_giou"] = loss_giou.sum() / num_boxes

        return losses

    def _get_src_permutation_idx(self, indices):

        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):

        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            "class": self.loss_labels,
            "boxes": self.loss_boxes,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, return_indices=False):

        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}


        indices = self.matcher(outputs_without_aux, targets)

        if return_indices:
            indices0_copy = indices
            indices_list = []


        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor(
            [num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()


        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))


        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                if return_indices:
                    indices_list.append(indices)
                for loss in self.losses:
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        if return_indices:
            indices_list.append(indices0_copy)
            return losses, indices_list

        return losses  


    def __repr__(self):
        head = "Criterion " + self.__class__.__name__
        print(self.matcher)
        body = [
            "matcher: {}".format(self.matcher.__repr__(_repr_indent=8)),
            "losses: {}".format(self.losses),
            "loss_class_type: {}".format(self.loss_class_type),
            "weight_dict: {}".format(self.weight_dict),
            "num_classes: {}".format(self.num_classes),
            "eos_coef: {}".format(self.eos_coef),
            "focal loss alpha: {}".format(self.alpha),
            "focal loss gamma: {}".format(self.gamma),
        ]
        _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)


@torch.no_grad()
def group_relative_advantage(rewards):
    valid = ~rewards.isnan()
    counts = valid.sum(dim=0).clamp_min(1)
    mean = rewards.masked_fill(~valid, 0).sum(dim=0) / counts
    centered = rewards - mean
    squared = centered.masked_fill(~valid, 0).square()
    std = (squared.sum(dim=0) / counts).sqrt().clamp_min(1e-6)
    return centered / std


def matched_log_probabilities(sampling_prob, indices, matched_positions):
    positions = torch.arange(indices.numel(), device=indices.device)
    first_draw = torch.full_like(sampling_prob, indices.numel(), dtype=torch.long)
    first_draw.scatter_reduce_(0, indices, positions, reduce="amin")
    available = first_draw.unsqueeze(0) >= matched_positions.unsqueeze(1)
    remaining_prob = sampling_prob.unsqueeze(0).masked_fill(~available, 0)
    conditional = remaining_prob / remaining_prob.sum(dim=1, keepdim=True).clamp_min(1e-12)
    weights = conditional.clamp_min(1e-12)
    matched_indices = indices[matched_positions].unsqueeze(1)
    return weights.gather(1, matched_indices).squeeze(1).log() - weights.sum(dim=1).log()


def compute_policy_loss(subsets, subset_costs, targets):
    keys = list(subsets)
    anchor = subsets[keys[0]]["sampling_prob"]
    image_losses = []
    for image, target in enumerate(targets):
        num_gt = len(target["boxes"])
        if num_gt == 0:
            continue
        rewards = anchor.new_full((len(keys), num_gt), float("nan"))
        for group, key in enumerate(keys):
            match = subset_costs[key][image]
            gt_indices = match["tgt_idx"].to(anchor.device)
            rewards[group, gt_indices] = -match["cost"].to(anchor.device)
        advantages = group_relative_advantage(rewards)
        terms = []
        for group, key in enumerate(keys):
            match = subset_costs[key][image]
            positions = match["pred_idx"].to(anchor.device)
            if not positions.numel():
                continue
            gt_indices = match["tgt_idx"].to(anchor.device)
            pack = subsets[key]
            log_probs = matched_log_probabilities(
                pack["sampling_prob"][image], pack["indices"][image], positions
            )
            terms.append(-advantages[group, gt_indices] * log_probs)
        if terms:
            image_losses.append(torch.cat(terms).mean())
    return torch.stack(image_losses).mean() if image_losses else anchor.new_zeros(())
