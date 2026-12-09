import torch
from .criterion import SetCriterion, get_world_size, is_dist_avail_and_initialized, compute_policy_loss

class TwoStageCriterion(SetCriterion):
    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        losses=["class", "boxes"],
        eos_coef=None,
        loss_class_type="focal_loss",
        alpha: float = 0.25,
        gamma: float = 2,
        two_stage_binary_cls=False,
    ):
        super().__init__(
            num_classes, matcher, weight_dict, losses, eos_coef, loss_class_type, alpha, gamma
        )
        self.two_stage_binary_cls = two_stage_binary_cls

    def forward(self, outputs, targets, return_indices=False):

        losses = {}

        subsets = outputs.pop("subset_predictions", None)
        if subsets:
            subset_costs = self.matcher.subset_cost(subsets, targets)
            losses["loss_pol"] = compute_policy_loss(subsets, subset_costs, targets)

        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        if return_indices:
            indices_list = {"indices": None, "aux_outputs": [], "enc_outputs": []}


        indices = self.matcher(outputs_without_aux, targets)
        if return_indices:
            indices_list["indices"] = indices


        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor(
            [num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()


        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))


        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                if return_indices:
                    indices_list["aux_outputs"].append(indices)
                for loss in self.losses:
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)


        if "enc_outputs" in outputs:
            enc_outputs = outputs["enc_outputs"]
            if self.two_stage_binary_cls:
                for bt in targets:
                    bt["labels"] = torch.zeros_like(bt["labels"])
            indices = self.matcher(enc_outputs, targets)
            if return_indices:
                indices_list["enc_outputs"].append(indices)
            for loss in self.losses:
                l_dict = self.get_loss(loss, enc_outputs, targets, indices, num_boxes)
                l_dict = {k + "_enc": v for k, v in l_dict.items()}
                losses.update(l_dict)


        if return_indices:
            return losses, indices_list
        return losses
