import copy
import logging

import numpy as np
import torch
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.structures import BitMasks, Instances
from detectron2.projects.point_rend import ColorAugSSDTransform


__all__ = ["MaskFormerSemanticDatasetMapper"]


def build_transform_gen(
        min_size_train,
        max_size_train,
        min_size_train_sampling,
        enabled_crop: bool,
        crop_params: dict,
        color_aug_ssd: bool,
        img_format: str,
        is_train: bool = True
):
    assert is_train, "Only support training augmentation."

    augmentations = []
    augmentations.append(
        T.ResizeShortestEdge(
            min_size_train,
            max_size_train,
            min_size_train_sampling
        )
    )
    if enabled_crop:
        augmentations.append(
            T.RandomCrop_CategoryAreaConstraint(
                **crop_params,
            )
        )
    if color_aug_ssd:
        augmentations.append(ColorAugSSDTransform(img_format=img_format))
    augmentations.append(T.RandomFlip())

    return augmentations


class MaskFormerSemanticDatasetMapper:


    def __init__(
            self,
            is_train=True,
            *,
            meta,
            augmentation,
            image_format,
            size_divisibility,
    ):

        self.is_train = is_train
        self.tfm_gens = augmentation
        self.img_format = image_format
        self.size_divisibility = size_divisibility
        self.ignore_label = meta.ignore_label

        logger = logging.getLogger(__name__)
        mode = "training" if is_train else "inference"
        logger.info(f"[{self.__class__.__name__}] Augmentations used in {mode}: {augmentation}")

    def __call__(self, dataset_dict):

        assert self.is_train, "MaskFormerSemanticDatasetMapper should only be used for training!"

        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)

        if "sem_seg_file_name" in dataset_dict:

            sem_seg_gt = utils.read_image(dataset_dict.pop("sem_seg_file_name")).astype("double")
        else:
            sem_seg_gt = None

        if sem_seg_gt is None:
            raise ValueError(
                "Cannot find 'sem_seg_file_name' for semantic segmentation dataset {}.".format(
                    dataset_dict["file_name"]
                )
            )

        aug_input = T.AugInput(image, sem_seg=sem_seg_gt)
        aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
        image = aug_input.image
        sem_seg_gt = aug_input.sem_seg


        image = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        if sem_seg_gt is not None:
            sem_seg_gt = torch.as_tensor(sem_seg_gt.astype("long"))

        if self.size_divisibility > 0:
            image_size = (image.shape[-2], image.shape[-1])
            padding_size = [
                0,
                self.size_divisibility - image_size[1],
                0,
                self.size_divisibility - image_size[0],
            ]
            image = F.pad(image, padding_size, value=128).contiguous()
            if sem_seg_gt is not None:
                sem_seg_gt = F.pad(sem_seg_gt, padding_size, value=self.ignore_label).contiguous()

        image_shape = (image.shape[-2], image.shape[-1])


        dataset_dict["image"] = image

        if sem_seg_gt is not None:
            dataset_dict["sem_seg"] = sem_seg_gt.long()

        if "annotations" in dataset_dict:
            raise ValueError("Semantic segmentation dataset should not have 'annotations'.")


        if sem_seg_gt is not None:
            sem_seg_gt = sem_seg_gt.numpy()
            instances = Instances(image_shape)
            classes = np.unique(sem_seg_gt)

            classes = classes[classes != self.ignore_label]
            instances.gt_classes = torch.tensor(classes, dtype=torch.int64)

            masks = []
            for class_id in classes:
                masks.append(sem_seg_gt == class_id)

            if len(masks) == 0:

                instances.gt_masks = torch.zeros((0, sem_seg_gt.shape[-2], sem_seg_gt.shape[-1]))
            else:
                masks = BitMasks(
                    torch.stack([torch.from_numpy(np.ascontiguousarray(x.copy())) for x in masks])
                )
                instances.gt_masks = masks.tensor

            instances.gt_boxes = masks.get_bounding_boxes()
            dataset_dict["instances"] = instances

        return dataset_dict
