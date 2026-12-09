from groundingdino.config import get_config
from groundingdino.config.configs.common.coco_schedule import modified_coco_scheduler


iter_per_epoch = 300
dataloader = get_config("common/data/odinw/aerialmaritimedrone_tiled.py").dataloader
optimizer = get_config("common/optim.py").AdamW
lr_multiplier = modified_coco_scheduler(10, 4, base_steps=iter_per_epoch)
train = get_config("common/train.py").train


train.output_dir = "odinw13/aerialmaritimedrone_tiled_cet"
train.max_iter = 10 * iter_per_epoch
train.clip_grad.enabled = True
train.clip_grad.params.max_norm = 0.1
train.clip_grad.params.norm_type = 2
train.seed = 42
train.eval_period = iter_per_epoch * 10
train.checkpointer=dict(period=iter_per_epoch * 10, max_to_keep=100)
train.fast_dev_run.enabled = False


optimizer.weight_decay = 1e-4
optimizer.params.lr_factor_func = lambda module_name: 0.1 if "backbone" in module_name else 1
optimizer.lr = 0.001


dataloader.train.dataset.filter_empty = False
dataloader.train.num_workers = 2
dataloader.train.total_batch_size = 2


dataloader.evaluator.output_dir = train.output_dir
