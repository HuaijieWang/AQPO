import datetime
import json
import logging
import os
import random
import re
import time
from pathlib import Path

import torch
from torch.amp import autocast
from torch.nn.parallel import DataParallel, DistributedDataParallel

from detectron2.config import LazyCall as L
from detectron2.config import LazyConfig
from detectron2.engine import SimpleTrainer, default_argument_parser, hooks, launch
from detectron2.engine.defaults import _try_get_key, create_ddp_model, setup_logger
from detectron2.evaluation import COCOEvaluator, print_csv_format
from detectron2.utils import comm
from detectron2.utils.env import seed_all_rng
from detectron2.utils.events import EventStorage
from detectron2.utils.file_io import PathManager

from groundingdino.models import build_model
from groundingdino.util import ema
from groundingdino.util.inference import inference_on_dataset
from groundingdino.util.lora_utils import DetectionLoraCheckpointer, apply_lora, get_lora_modules
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.task_memory import TaskMemory
from groundingdino.util.utils import clean_state_dict
from groundingdino.config.configs.common.data.odinw.mapping_classes import ODINW_13_FILE_MAPPING

torch.backends.cudnn.enabled = False

TASK_CONFIGS = (
    "test_aquarium.py",
    "test_VehiclesOpenImages.py",
    "test_CottontailRabbits.py",
    "test_AerialMaritimeDrone_tiled.py",
    "test_pistols.py",
    "test_NorthAmericaMushrooms.py",
    "test_thermalDogsAndPeople.py",
    "test_PascalVoc.py",
    "test_ShellfishOpenImages.py",
    "test_Packages.py",
    "test_Raccoon.py",
    "test_Egohands_generic.py",
    "test_pothole.py",
)


def setup_run_logger():
    rank = comm.get_rank()
    setup_logger(distributed_rank=rank, name="fvcore")
    return setup_logger(distributed_rank=rank)


def default_setup(cfg, args):
    output_dir = _try_get_key(cfg, "OUTPUT_DIR", "output_dir", "train.output_dir")
    if comm.is_main_process() and output_dir:
        PathManager.mkdirs(output_dir)
    if not (hasattr(args, "eval_only") and args.eval_only):
        torch.backends.cudnn.benchmark = _try_get_key(
            cfg, "CUDNN_BENCHMARK", "train.cudnn_benchmark", default=False
        )


class Trainer(SimpleTrainer):
    def __init__(self, model, dataloader, optimizer, amp=False, clip_grad_params=None, grad_scaler=None):
        super().__init__(model=model, data_loader=dataloader, optimizer=optimizer)
        if isinstance(model, DistributedDataParallel):
            assert not (model.device_ids and len(model.device_ids) > 1)
        assert not isinstance(model, DataParallel)
        if amp and grad_scaler is None:
            from torch.cuda.amp import GradScaler
            grad_scaler = GradScaler()
        self.grad_scaler = grad_scaler
        self.amp = amp
        self.clip_grad_params = clip_grad_params

    def run_step(self):
        assert self.model.training, "[Trainer] model was changed to eval mode!"
        assert torch.cuda.is_available(), "[Trainer] CUDA is required for AMP training!"
        start = time.perf_counter()
        data = next(self._data_loader_iter)
        data_time = time.perf_counter() - start
        with autocast("cuda", enabled=self.amp):
            loss_dict = self.model(data)
            if isinstance(loss_dict, torch.Tensor):
                losses = loss_dict
                loss_dict = {"total_loss": loss_dict}
            else:
                losses = sum(v for k, v in loss_dict.items() if ("loss" in k) and torch.is_tensor(v))
        if self.amp:
            self.grad_scaler.scale(losses).backward()
            if self.clip_grad_params is not None:
                self.grad_scaler.unscale_(self.optimizer)
                self.clip_grads(self.model.parameters())
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
            self.optimizer.zero_grad()
        else:
            losses.backward()
            if self.clip_grad_params is not None:
                self.clip_grads(self.model.parameters())
            self.optimizer.step()
            self.optimizer.zero_grad()
        self._write_metrics(loss_dict, data_time)

    def clip_grads(self, params):
        params = list(filter(lambda p: p.requires_grad and p.grad is not None, params))
        if len(params) > 0:
            return torch.nn.utils.clip_grad_norm_(parameters=params, **self.clip_grad_params)

    def state_dict(self):
        ret = super().state_dict()
        if self.grad_scaler and self.amp:
            ret["grad_scaler"] = self.grad_scaler.state_dict()
        return ret

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        if self.grad_scaler and self.amp:
            self.grad_scaler.load_state_dict(state_dict["grad_scaler"])

    def before_train(self):
        model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
        if hasattr(model, "before_train"):
            model.before_train()
        return super().before_train()

    def after_train(self):
        model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
        if hasattr(model, "after_train"):
            model.after_train()
        return super().after_train()

    def train(self, start_iter: int, max_iter: int):
        logger = logging.getLogger(__name__)
        logger.info("Starting training from iteration %s", start_iter)
        self.iter = self.start_iter = start_iter
        self.max_iter = max_iter
        with EventStorage(start_iter) as self.storage:
            try:
                self.before_train()
                for self.iter in range(start_iter, max_iter):
                    if self.iter == max_iter // 2:
                        TaskMemory().enable_per_class()
                    self.before_step()
                    self.run_step()
                    self.after_step()
                self.iter += 1
            except Exception:
                logger.exception("Exception during training:")
                raise
            finally:
                self.after_train()


class PeriodicCheckpointer(hooks.PeriodicCheckpointer):
    def after_train(self):
        self.step(self.max_iter)
        return super().after_train()


def load_model(model_config_path, model_checkpoint_path, lora_state=None):
    cfg_model = SLConfig.fromfile(model_config_path)
    cfg_model.device = "cuda"
    model = build_model(cfg_model)
    checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
    model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    if getattr(cfg_model, "use_classwise_lora", False):
        model.load_custom_attention()
        lora_modules = get_lora_modules(model, cfg_model.lora_out_min)
        apply_lora(
            modules=lora_modules,
            r=cfg_model.lora_r,
            lora_alpha=cfg_model.lora_alpha,
            lora_dropout=cfg_model.lora_dropout,
        )
        lora_params = [
            p for n, p in model.named_parameters() if re.fullmatch(".*lora_.*", n) and p.requires_grad
        ]
        for param in model.parameters():
            param.requires_grad = False
        for param in lora_params:
            param.requires_grad = True
    if lora_state is not None:
        incompatible = model.load_state_dict(lora_state, strict=False)
        missing_lora = [key for key in incompatible.missing_keys if "lora_" in key]
        if missing_lora or incompatible.unexpected_keys:
            raise RuntimeError(f"Missing LoRA keys: {missing_lora}; unexpected keys: {incompatible.unexpected_keys}")
    return model


def do_test(cfg, model, output_dir=None, eval_only=False):
    logger = logging.getLogger("detectron2")
    evaluator = instantiate_evaluator(cfg)
    logger.info("Run evaluation under eval-only mode" if eval_only else "Run evaluation")
    ret = inference_on_dataset(
        model,
        instantiate(cfg.dataloader.test),
        cfg.dataloader.test.dataset.names,
        evaluator,
        output_dir=output_dir,
    )
    print_csv_format(ret)
    returns = {"bbox": ret["bbox"]}
    return returns


def instantiate_evaluator(cfg):
    from detectron2.config import instantiate
    return instantiate(
        L(COCOEvaluator)(
            dataset_name=cfg.dataloader.test.dataset.names,
        )
    )


def instantiate(cfg_node):
    from detectron2.config import instantiate as _instantiate
    return _instantiate(cfg_node)


def do_train(args, cfg):
    model = load_model(args.model_config_file, args.model_checkpoint_path)
    model.to(cfg.train.device)
    cfg.optimizer.params.model = model
    cfg.optimizer.weight_decay = args.lora_weight_decay
    cfg.optimizer.lr = args.lora_lr
    optim = instantiate(cfg.optimizer)
    train_loader = instantiate(cfg.dataloader.train)
    model = create_ddp_model(model, **cfg.train.ddp)
    ema.may_build_model_ema(cfg, model)
    trainer = Trainer(
        model=model,
        dataloader=train_loader,
        optimizer=optim,
        amp=cfg.train.amp.enabled,
        clip_grad_params=cfg.train.clip_grad.params if cfg.train.clip_grad.enabled else None,
    )
    checkpointer = DetectionLoraCheckpointer(
        model,
        cfg.train.output_dir,
        trainer=trainer,
        args=vars(args),
    )
    writers = None
    if comm.is_main_process():
        output_dir = cfg.train.output_dir
        PathManager.mkdirs(output_dir)
        from detectron2.utils.events import CommonMetricPrinter
        writers = [CommonMetricPrinter(cfg.train.max_iter)]
    trainer.register_hooks(
        [
            hooks.IterationTimer(),
            ema.EMAHook(cfg, model) if cfg.train.model_ema.enabled else None,
            hooks.LRScheduler(scheduler=instantiate(cfg.lr_multiplier)),
            PeriodicCheckpointer(checkpointer, **cfg.train.checkpointer, file_prefix="lora")
            if comm.is_main_process()
            else None,
            hooks.EvalHook(cfg.train.eval_period, lambda: do_test(cfg, model)),
            hooks.PeriodicWriter(writers, period=cfg.train.log_period) if comm.is_main_process() else None,
        ]
    )
    checkpointer.resume_or_load(cfg.train.init_checkpoint, resume=args.resume)
    TaskMemory().current_task = cfg.dataloader.train.dataset.names.split("_")[0].lower()
    trainer.train(0, cfg.train.max_iter)
    TaskMemory().end_task()
    if comm.is_main_process():
        checkpointer.save(
            "lora_final",
            task_name=cfg.dataloader.train.dataset.names,
            task_index=TaskMemory().task_index,
        )


def main(args):
    seed_all_rng(args.seed)
    logger = setup_run_logger()
    config_dirs = args.config_file
    TaskMemory().task_mapping = ODINW_13_FILE_MAPPING
    ow_config_files = [os.path.join(config_dirs, "for_train", name) for name in TASK_CONFIGS]
    if args.shuffle_tasks:
        random.shuffle(ow_config_files)
    start_time = datetime.datetime.now()
    for ow_config_file in ow_config_files:
        torch.cuda.empty_cache()
        args.config_file = ow_config_file
        cfg = LazyConfig.load(ow_config_file)
        cfg = LazyConfig.apply_overrides(cfg, args.opts)
        cfg.train.output_dir = os.path.join(args.output_dir, cfg.train.output_dir)
        default_setup(cfg, args)
        if not args.eval_only:
            do_train(args, cfg)
    checkpoint_path = args.lora_checkpoint_path
    if checkpoint_path is None:
        if args.eval_only and Path(args.model_checkpoint_path).name == "model_final.pth":
            checkpoint_path = args.model_checkpoint_path
        else:
            checkpoint_path = Path(args.output_dir) / "last_lora.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    lora_state = clean_state_dict(checkpoint["model"])
    coco_config_file = os.path.join(config_dirs, "test_zero_shot_coco.py")
    args.eval_only = True
    if os.path.exists(coco_config_file):
        ow_config_files += [coco_config_file]
    json_paths = {}
    for ow_config_file in ow_config_files:
        torch.cuda.empty_cache()
        args.config_file = ow_config_file
        cfg = LazyConfig.load(args.config_file)
        cfg = LazyConfig.apply_overrides(cfg, args.opts)
        cfg.train.output_dir = os.path.join(args.output_dir, cfg.train.output_dir)
        default_setup(cfg, args)
        model = load_model(
            args.model_config_file,
            args.model_checkpoint_path,
            lora_state=lora_state,
        )
        model.unfreeze_module(model)
        model.to(cfg.train.device)
        model = create_ddp_model(model)
        ema.may_build_model_ema(cfg, model)
        if cfg.train.model_ema.enabled and cfg.train.model_ema.use_ema_weights_for_eval_only:
            ema.apply_model_ema(model)
        json_path = os.path.join(cfg.train.output_dir, "result.json")
        json_paths[ow_config_file] = json_path
        res = do_test(cfg, model, args.output_dir, eval_only=True)
        with open(json_path, "w") as jf:
            json.dump(res, jf)
    avg_res = {}
    for k, v in json_paths.items():
        with open(v, "r") as jf:
            res = json.load(jf)
            if "bbox" in res:
                avg_res[k] = res["bbox"]["AP"]
    logger.info("AP results: %s", avg_res)
    summed = 0
    coco_count = 0
    for k, v in avg_res.items():
        if k != coco_config_file:
            summed += v
        else:
            coco_count += 1
    logger.info("average AP: %s", summed / (len(avg_res) - coco_count))
    if coco_config_file in avg_res:
        logger.info("AP on COCO: %s", avg_res[coco_config_file])
    logger.info("Elapsed time: %s", datetime.datetime.now() - start_time)


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument("--model-config-file", "-c", type=str, required=True)
    parser.add_argument("--model-checkpoint-path", "-p", type=str, required=True)
    parser.add_argument("--lora-checkpoint-path", type=Path)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="output/odinw13")
    parser.add_argument("--shuffle-tasks", action="store_true")
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--lora-weight-decay", type=float, default=0.0)
    args = parser.parse_args()
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
