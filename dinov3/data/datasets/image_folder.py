import logging
from typing import Callable, Optional

import numpy as np
from torchvision.datasets import ImageFolder as _TorchvisionImageFolder

logger = logging.getLogger("dinov3")


class ImageFolder(_TorchvisionImageFolder):
    """Folder-of-folders classification dataset compatible with the DINOv3 eval pipeline.

    Expects:
        <root>/<class_a>/*.{jpg,jpeg,png,...}
        <root>/<class_b>/*.{jpg,jpeg,png,...}
        ...

    Provides ``get_target`` / ``get_targets`` so it integrates with the linear,
    log_regression and knn evaluators without requiring ImageNet-style ``extra``
    metadata files.
    """

    def __init__(
        self,
        *,
        root: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        transforms: Optional[Callable] = None,
    ) -> None:
        if transforms is not None and (transform is not None or target_transform is not None):
            raise ValueError(
                "ImageFolder accepts either `transforms` or `transform`/`target_transform`, not both."
            )
        super().__init__(
            root=root,
            transform=transform,
            target_transform=target_transform,
        )
        if transforms is not None:
            self.transforms = transforms
        logger.info(f"ImageFolder(root={root}): {len(self)} images, {len(self.classes)} classes")

    def get_target(self, index: int) -> int:
        return int(self.samples[index][1])

    def get_targets(self) -> np.ndarray:
        return np.asarray(self.targets, dtype=np.int64)
