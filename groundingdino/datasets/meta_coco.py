import numpy as np
from fvcore.common.file_io import PathManager
from pycocotools.coco import COCO

import contextlib
import io
import os
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode


__all__ = ["register_meta_coco"]


def load_coco_json(json_file, image_root, metadata, dataset_name):

    is_shots = "shot" in dataset_name
    if is_shots:
        fileids = {}
        split_dir = os.path.join("datasets", "cocosplit")
        if "seed" in dataset_name:
            shot = dataset_name.split("_")[-2].split("shot")[0]
            seed = int(dataset_name.split("_seed")[-1])
            split_dir = os.path.join(split_dir, "seed{}".format(seed))
        else:
            shot = dataset_name.split("_")[-1].split("shot")[0]
        for idx, cls in enumerate(metadata["thing_classes"]):
            json_file = os.path.join(
                split_dir, "full_box_{}shot_{}_trainval.json".format(shot, cls)
            )
            json_file = PathManager.get_local_path(json_file)
            with contextlib.redirect_stdout(io.StringIO()):
                coco_api = COCO(json_file)
            img_ids = sorted(list(coco_api.imgs.keys()))
            imgs = coco_api.loadImgs(img_ids)
            anns = [coco_api.imgToAnns[img_id] for img_id in img_ids]
            fileids[idx] = list(zip(imgs, anns))
    else:
        json_file = PathManager.get_local_path(json_file)
        with contextlib.redirect_stdout(io.StringIO()):
            coco_api = COCO(json_file)

        img_ids = sorted(list(coco_api.imgs.keys()))
        imgs = coco_api.loadImgs(img_ids)
        anns = [coco_api.imgToAnns[img_id] for img_id in img_ids]
        imgs_anns = list(zip(imgs, anns))
        
    id_map = metadata["thing_dataset_id_to_contiguous_id"]
    target_dataset_cls_id = metadata["target_dataset_cls_id"]
    
    dataset_dicts = []
    ann_keys = ["iscrowd", "bbox", "category_id"]
    targets_cls_id = metadata["target_cls"]
    
    if is_shots:
        for _, fileids_ in fileids.items():
            dicts = []
            for (img_dict, anno_dict_list) in fileids_:
                for anno in anno_dict_list:
                    record = {}
                    record["file_name"] = os.path.join(
                        image_root, img_dict["file_name"]
                    )
                    record["height"] = img_dict["height"]
                    record["width"] = img_dict["width"]
                    image_id = record["image_id"] = img_dict["id"]

                    assert anno["image_id"] == image_id
                    assert anno.get("ignore", 0) == 0

                    obj = {key: anno[key] for key in ann_keys if key in anno}

                    obj["bbox_mode"] = BoxMode.XYWH_ABS

                    if obj["category_id"] in target_dataset_cls_id:
                        obj["category_id"] = id_map[obj["category_id"]]
                        record["annotations"] = [obj]
                        record["target_cls"] = np.array(list(targets_cls_id))
                        dicts.append(record)
            if len(dicts) > int(shot):
                dicts = np.random.choice(dicts, int(shot), replace=False)
            dataset_dicts.extend(dicts)
    else:
        for (img_dict, anno_dict_list) in imgs_anns:
            record = {}
            record["file_name"] = os.path.join(
                image_root, img_dict["file_name"]
            )
            record["height"] = img_dict["height"]
            record["width"] = img_dict["width"]
            image_id = record["image_id"] = img_dict["id"]

            objs = []
            for anno in anno_dict_list:
                assert anno["image_id"] == image_id
                assert anno.get("ignore", 0) == 0

                obj = {key: anno[key] for key in ann_keys if key in anno}

                obj["bbox_mode"] = BoxMode.XYWH_ABS

                if obj["category_id"] in target_dataset_cls_id:
                    obj["category_id"] = id_map[obj["category_id"]]
                    objs.append(obj)
            record["annotations"] = objs
            record["target_cls"] = np.array(list(targets_cls_id))
            dataset_dicts.append(record)

    return dataset_dicts


def register_meta_coco(name, metadata, imgdir, annofile):
    DatasetCatalog.register(
        name,
        lambda: load_coco_json(annofile, imgdir, metadata, name),
    )


    if ("_base" in name or "_novel" in name):
        if  "_all" not in name:
            split = "base" if "_base" in name else "novel"
            metadata["target_dataset_cls_id"] = metadata[
                "{}_dataset_id_to_contiguous_id".format(split)].keys()    
        
            total_valid_dataset_id = list(metadata["thing_dataset_id_to_contiguous_id"].keys())
            metadata["target_cls"] = [total_valid_dataset_id.index(d_id) for d_id in metadata["target_dataset_cls_id"]]
            
            metadata["thing_dataset_id_to_contiguous_id"] = metadata[
                "{}_dataset_id_to_contiguous_id".format(split)
            ]
            metadata["thing_classes"] = metadata["{}_classes".format(split)]
            
        else:
            split = "base" if "_base" in name else "novel"
            metadata["target_dataset_cls_id"] = metadata[
                "{}_dataset_id_to_contiguous_id".format(split)].keys()    
            total_valid_dataset_id = list(metadata["thing_dataset_id_to_contiguous_id"].keys())
            metadata["target_cls"] = [total_valid_dataset_id.index(d_id) for d_id in metadata["target_dataset_cls_id"]]
            
    MetadataCatalog.get(name).set(
        json_file=annofile,
        image_root=imgdir,
        evaluator_type="coco",
        dirname="datasets/coco",
        **metadata,
    )
