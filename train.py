from pathlib import Path

import albumentations as alb
import h5py
import numpy as np
import torch
import torchvision.transforms as transforms

from evaluate import evaluate_model
from model_fastdepth import DepthModel


class Train:
    def __init__(self, config: dict):
        data_cfg = config["data"]
        train_cfg = config["train"]

        self.train_root = Path(data_cfg["train"])
        self.val_root = Path(data_cfg["val"])
        self.save_dir = Path(data_cfg["save_dir"])
        self.max_depth = float(train_cfg["max_depth"])
        self.epochs = int(train_cfg["epochs"])
        self.batch_size = int(train_cfg["batch_size"])
        self.lr = float(train_cfg["lr"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.transform = alb.Compose(
            [
                alb.HorizontalFlip(p=0.5),
                alb.RandomCrop(height=224, width=224),
                alb.RandomBrightnessContrast(p=0.2),
                alb.HueSaturationValue(p=0.2),
            ],
            additional_targets={"depth": "mask"},
        )
        self.rgb_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.model = DepthModel().to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def dataloader(self, data_filepath: str):
        with h5py.File(data_filepath, mode="r") as f:
            rgb = np.transpose(np.asarray(f["rgb"]), (1, 2, 0))
            depth = np.asarray(f["depth"], dtype=np.float32)
        sample = self.transform(image=rgb, depth=depth)
        return sample["image"], sample["depth"]

    def tensorloader(self, rgb, depth):
        tensor_rgb = self.rgb_transform(rgb)
        tensor_depth = torch.from_numpy(depth).float()
        tensor_depth = tensor_depth / self.max_depth
        tensor_depth = tensor_depth.unsqueeze(0)  # (1, 224, 224)

        return tensor_rgb, tensor_depth

    def masked_l1(self, pred, target):
        mask = target > 0
        return ((pred - target).abs() * mask).sum() / mask.sum().clamp_min(1)
