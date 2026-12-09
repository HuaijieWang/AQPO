from .criterion import SetCriterion
from .base_criterion import BaseCriterion
from .two_stage_criterion import TwoStageCriterion
from ..matcher import build_matcher
import copy

def build_criterion(args):
    base_weight_dict={
        "loss_class": 1,
        "loss_bbox": 5.0,
        "loss_giou": 2.0,
    }


    weight_dict = copy.deepcopy(base_weight_dict)
    weight_dict["loss_pol"] = 0.1
    if args.aux_loss:
        aux_weight_dict = {}
        aux_weight_dict.update({k + "_enc": v for k, v in base_weight_dict.items()})
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f"_{i}": v for k, v in base_weight_dict.items()})
        weight_dict.update(aux_weight_dict)
        
    return TwoStageCriterion(num_classes=args.max_text_len,
                      matcher=build_matcher(args),
                      weight_dict=weight_dict)
