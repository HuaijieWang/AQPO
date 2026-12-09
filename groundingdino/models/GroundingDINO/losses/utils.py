import torch
import torch.nn.functional as F


def reduce_loss(loss, reduction):

    reduction_enum = F._Reduction.get_enum(reduction)

    if reduction_enum == 0:
        return loss
    elif reduction_enum == 1:
        return loss.mean()
    elif reduction_enum == 2:
        return loss.sum()


def weight_reduce_loss(loss, weight=None, reduction="mean", avg_factor=None):


    if weight is not None:
        loss = loss * weight


    if avg_factor is None:
        loss = reduce_loss(loss, reduction)
    else:

        if reduction == "mean":

            eps = torch.finfo(loss.dtype).eps
            loss = loss.sum() / (avg_factor + eps)

        elif reduction != "none":
            raise ValueError('avg_factor can not be used with reduction="sum"')
    return loss
