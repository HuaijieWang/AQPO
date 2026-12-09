from .detr_dataset_mapper import DetrDatasetMapper, SelfSupervisionDetrDatasetMapper
from .coco_wo_voc import *
from .incremental_voc import *
from .dataset_mappers import (
    COCOInstanceNewBaselineDatasetMapper,
    COCOPanopticNewBaselineDatasetMapper,
    MaskFormerSemanticDatasetMapper,
    MaskFormerInstanceDatasetMapper,
    MaskFormerPanopticDatasetMapper,
)
from . import datasets
from .transforms import ColorAugSSDTransform

from .builtin import register_all_coco, register_all_lvis, register_all_pascal_voc
