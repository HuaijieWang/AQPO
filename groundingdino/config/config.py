import os
import pkg_resources
from omegaconf import OmegaConf

from detectron2.config import LazyConfig


def try_get_key(cfg, *keys, default=None):

    for k in keys:
        none = object()
        p = OmegaConf.select(cfg, k, default=none)
        if p is not none:
            return p
    return default


def get_config(config_path):

    cfg_file = pkg_resources.resource_filename(
        "groundingdino.config", os.path.join("configs", config_path)
    )
    if not os.path.exists(cfg_file):
        raise RuntimeError("{} not available in groundingdino configs!".format(config_path))
    cfg = LazyConfig.load(cfg_file)
    return cfg
