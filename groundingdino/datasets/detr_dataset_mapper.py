import copy
import logging
import numpy as np
import torch

from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
import cv2

__all__ = ["DetrDatasetMapper", "SelfSupervisionDetrDatasetMapper"]


class DetrDatasetMapper:


    def __init__(
        self,
        augmentation,
        augmentation_with_crop,
        is_train=True,
        mask_on=False,
        img_format="RGB",
        categories_names=[],
        **kwargs,
    ):
        self.mask_on = mask_on
        self.augmentation = augmentation
        self.augmentation_with_crop = augmentation_with_crop
        logging.getLogger(__name__).info(
            "Full TransformGens used in training: {}, crop: {}".format(
                str(self.augmentation), str(self.augmentation_with_crop)
            )
        )

        self.img_format = img_format
        self.is_train = is_train
        
        self.categories_names = categories_names
        assert len(categories_names) > 0
        self.categories_names = categories_names

    def __call__(self, dataset_dict):

        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)

        if self.augmentation_with_crop is None:
            image, transforms = T.apply_transform_gens(self.augmentation, image)
        else:
            if np.random.rand() > 0.5:
                image, transforms = T.apply_transform_gens(self.augmentation, image)
            else:
                image, transforms = T.apply_transform_gens(self.augmentation_with_crop, image)

        image_shape = image.shape[:2]


        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        categories_names = self.categories_names
        captions = ".".join(categories_names) + "."
        dataset_dict["captions"] = captions
        
        if not self.is_train:

            dataset_dict.pop("annotations", None)
            return dataset_dict

        if "annotations" in dataset_dict:

            for anno in dataset_dict["annotations"]:
                if not self.mask_on:
                    anno.pop("segmentation", None)
                anno.pop("keypoints", None)


            annos = [
                utils.transform_instance_annotations(obj, transforms, image_shape)
                for obj in dataset_dict.pop("annotations")
                if obj.get("iscrowd", 0) == 0
            ]
            instances = utils.annotations_to_instances(annos, image_shape)


            dataset_dict["instances"] = utils.filter_empty_instances(instances)
        return dataset_dict


class SelfSupervisionDetrDatasetMapper:


    def __init__(
        self,
        augmentation,
        augmentation_with_crop,
        is_train=True,
        mask_on=False,
        img_format="RGB",
        **kwargs,
    ):
        self.mask_on = mask_on
        self.augmentation = augmentation
        self.augmentation_with_crop = augmentation_with_crop
        logging.getLogger(__name__).info(
            "Full TransformGens used in training: {}, crop: {}".format(
                str(self.augmentation), str(self.augmentation_with_crop)
            )
        )

        self.img_format = img_format
        self.is_train = is_train

    def selective_search(self, img, h, w, res_size=128):
        img_det = np.array(img)
        ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()

        if res_size is not None:
            img_det = cv2.resize(img_det, (res_size, res_size))

        ss.setBaseImage(img_det)
        ss.switchToSelectiveSearchFast(50 + int(np.random.rand(1) * 100),
                                       50 + int(np.random.rand(1) * 100))
        boxes = ss.process().astype('float32')

        if res_size is not None:
            boxes /= res_size
            boxes *= np.array([w, h, w, h])

        boxes[..., 2] = boxes[..., 0] + boxes[..., 2]
        boxes[..., 3] = boxes[..., 1] + boxes[..., 3]
        return boxes


    def __call__(self, dataset_dict):

        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)

        if self.augmentation_with_crop is None:
            image, transforms = T.apply_transform_gens(self.augmentation, image)
        else:
            if np.random.rand() > 0.5:
                image, transforms = T.apply_transform_gens(self.augmentation, image)
            else:
                image, transforms = T.apply_transform_gens(self.augmentation_with_crop, image)

        image_shape = image.shape[:2]
        
        if self.is_train:
            patch_boxes = self.selective_search(img=image, h=image.shape[0], w=image.shape[1], res_size=128)
            dataset_dict["patch_boxes"] = patch_boxes


        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))

        if not self.is_train:

            dataset_dict.pop("annotations", None)
            return dataset_dict

        if "annotations" in dataset_dict:

            for anno in dataset_dict["annotations"]:
                if not self.mask_on:
                    anno.pop("segmentation", None)
                anno.pop("keypoints", None)


            annos = [
                utils.transform_instance_annotations(obj, transforms, image_shape)
                for obj in dataset_dict.pop("annotations")
                if obj.get("iscrowd", 0) == 0
            ]
            instances = utils.annotations_to_instances(annos, image_shape)
            dataset_dict["instances"] = utils.filter_empty_instances(instances)

        return dataset_dict
