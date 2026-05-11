"""Run the official DINOv3 linear-probe training (eval_linear_with_model)
on a torchvision-ImageFolder-style dataset, using local pretrained
backbone weights.

This script does not reimplement training logic. It only composes
functions that already exist in the repo:

  - dinov3.hub.backbones.dinov3_vitl16     (loads the backbone with local weights)
  - dinov3.eval.linear.eval_linear_with_model
  - dinov3.eval.linear.LinearEvalConfig / TrainConfig / EvalConfig / TransformConfig / FewShotConfig
  - dinov3.eval.setup.ModelConfig
  - dinov3.run.init.job_context

Hyperparameters are the repo defaults (see dinov3/eval/linear.py):
  - batch_size=128 / num_workers=8
  - 13-LR sweep (1e-5 ... 0.1) scaled by batch_size * world_size / 256
  - n_last_blocks_list=(1,)
  - SGD(momentum=0.9, weight_decay=0)
  - CosineAnnealingLR(T_max=epochs*epoch_length, eta_min=0)
  - CrossEntropyLoss
  - epochs=10, epoch_length=1250
  - resize_size=256, crop_size=224
  - train transform: RandomResizedCrop(224, BICUBIC) + RandomHorizontalFlip(0.5) + Normalize
  - val   transform: Resize(256) + CenterCrop(224) + Normalize

Usage (single GPU, plain python):

  PYTHONPATH=${PWD} python scripts/train_linear_imagefolder.py \\
      --weights /path/to/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \\
      --train-dir /path/to/data/train \\
      --val-dir   /path/to/data/val \\
      --output-dir /path/to/runs/dinov3_vitl16_linear

The repo's distributed wrapper auto-detects single-process launch
(see dinov3/distributed/torch_distributed_wrapper.py:150-160) and
fills in MASTER_ADDR/PORT/RANK/WORLD_SIZE for you, so torchrun is
not required.
"""

import argparse

import torch

from dinov3.checkpointer import CheckpointRetentionPolicy
from dinov3.eval.linear import (
    EvalConfig,
    FewShotConfig,
    LinearEvalConfig,
    TrainConfig,
    TransformConfig,
    eval_linear_with_model,
)
from dinov3.eval.setup import ModelConfig
from dinov3.hub.backbones import dinov3_vitl16
from dinov3.run.init import job_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True,
                        help="Path to the local dinov3_vitl16 pretrained .pth file.")
    parser.add_argument("--train-dir", required=True,
                        help="Path to train/ directory (ImageFolder layout).")
    parser.add_argument("--val-dir", required=True,
                        help="Path to val/ directory (ImageFolder layout).")
    parser.add_argument("--output-dir", required=True,
                        help="Where to write checkpoints and results.")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of epochs. Default = repo default (10).")
    parser.add_argument("--epoch-length", type=int, default=None,
                        help="Iterations per epoch. Default = repo default (1250). "
                             "Set to ceil(num_train_images / batch_size) for one "
                             "real dataset pass per epoch.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Per-GPU train batch size. Default = repo default (128).")
    parser.add_argument("--learning-rates", type=str, default=None,
                        help="Comma-separated list of base LRs to sweep. "
                             "Each LR is then scaled by batch_size*world_size/256. "
                             "Default = repo default "
                             "(1e-5,2e-5,5e-5,1e-4,2e-4,5e-4,1e-3,2e-3,5e-3,1e-2,2e-2,5e-2,0.1). "
                             "Example: --learning-rates 1e-3,1e-2")
    parser.add_argument("--keep-checkpoints", type=str, default="best",
                        choices=["none", "best", "last", "last_and_best", "all"],
                        help="Which checkpoint(s) to keep after training. "
                             "Default 'best' preserves the best-val checkpoint "
                             "(repo default 'none' deletes everything).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_dataset_str = f"ImageFolder:root={args.train_dir}"
    val_dataset_str = f"ImageFolder:root={args.val_dir}"

    train_kwargs = dict(
        dataset=train_dataset_str,
        val_dataset=val_dataset_str,
        checkpoint_retention_policy=CheckpointRetentionPolicy(args.keep_checkpoints),
    )
    if args.epochs is not None:
        train_kwargs["epochs"] = args.epochs
    if args.epoch_length is not None:
        train_kwargs["epoch_length"] = args.epoch_length
    if args.batch_size is not None:
        train_kwargs["batch_size"] = args.batch_size
    if args.learning_rates is not None:
        train_kwargs["learning_rates"] = tuple(
            float(x) for x in args.learning_rates.split(",") if x.strip()
        )

    config = LinearEvalConfig(
        model=ModelConfig(),
        train=TrainConfig(**train_kwargs),
        eval=EvalConfig(),
        transform=TransformConfig(),
        few_shot=FewShotConfig(),
        output_dir=args.output_dir,
    )

    with job_context(output_dir=args.output_dir):
        backbone = dinov3_vitl16(weights=args.weights)
        backbone.cuda()
        backbone.eval()

        eval_linear_with_model(
            model=backbone,
            autocast_dtype=torch.float,
            config=config,
        )


if __name__ == "__main__":
    main()
