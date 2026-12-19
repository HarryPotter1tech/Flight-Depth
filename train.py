from pathlib import Path
from typing import Any

import albumentations as alb
import torch
import torchvision.transforms as transforms

from dataloader import Dataloader
from evaluate import Evaluate
from model_fastdepth import DepthModel


class Train:
    save_dir: Path
    num_workers: int
    max_depth: float
    epochs: int
    batch_size: int
    lr: float
    device: str
    model: DepthModel
    optimizer: torch.optim.Adam

    def __init__(self, config: dict[str, Any]) -> None:
        data_cfg: dict[str, Any] = config["data"]
        train_cfg: dict[str, Any] = config["train"]

        self.save_dir = Path(data_cfg["save_dir"])
        self.num_workers = int(data_cfg.get("num_workers", 4))
        self.max_depth = float(train_cfg["max_depth"])
        self.epochs = int(train_cfg["epochs"])
        self.batch_size = int(train_cfg["batch_size"])
        self.lr = float(train_cfg["lr"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = DepthModel().to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    @staticmethod
    def dataenhance() -> alb.Compose:
        return alb.Compose(
            [
                alb.HorizontalFlip(p=0.5),
                alb.RandomCrop(height=224, width=224),
                alb.RandomBrightnessContrast(p=0.2),
                alb.HueSaturationValue(p=0.2),
            ],
            additional_targets={"depth": "mask"},
        )

    @staticmethod
    def rgbnormalizer() -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    def masked_l1(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mask: torch.Tensor = target > 0
        return ((pred - target).abs() * mask).sum() / mask.sum().clamp_min(1)

    def loop(
        self,
        train_files: list[Path],
        val_files: list[Path],
    ) -> None:
        transform: alb.Compose = self.dataenhance()
        rgbnorm: transforms.Compose = self.rgbnormalizer()

        print(
            f"train: {len(train_files)} files | val: {len(val_files)} files | "
            f"device: {self.device}"
        )

        train_loader: Dataloader = Dataloader(
            train_files,
            transform,
            rgbnorm,
            self.max_depth,
            self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )
        val_loader: Dataloader = Dataloader(
            val_files,
            transform,
            rgbnorm,
            self.max_depth,
            self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            persistent_workers=False,
        )
        val_rgbs: torch.Tensor
        val_depths: torch.Tensor
        val_rgbs, val_depths = val_loader.alltensors()
        self.save_dir.mkdir(parents=True, exist_ok=True)
        best_rmse: float = float("inf")

        epoch: int
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            loss_sum: float = 0.0
            steps: int = 0

            rgb: torch.Tensor
            depth: torch.Tensor
            for rgb, depth in train_loader:
                rgb = rgb.to(self.device, non_blocking=True)
                depth = depth.to(self.device, non_blocking=True)

                self.optimizer.zero_grad(set_to_none=True)
                pred: torch.Tensor = self.model(rgb)
                loss: torch.Tensor = self.masked_l1(pred, depth)
                loss.backward()
                self.optimizer.step()

                loss_sum += loss.item()
                steps += 1

            metrics: dict[str, float] = Evaluate.evaluate_model(
                self.model,
                val_rgbs,
                val_depths,
                self.device,
                self.batch_size,
                max_depth=self.max_depth,
            )
            train_l1: float = loss_sum / max(steps, 1) * self.max_depth
            print(
                f"epoch {epoch:02d} | train L1 {train_l1:.3f}m | "
                f"val MAE {metrics['mae']:.3f}m RMSE {metrics['rmse']:.3f}m "
                f"absrel {metrics['absrel']:.3f} d1 {metrics['d1']:.3f}"
            )

            torch.save(
                {
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "epoch": epoch,
                    "val_rmse": metrics["rmse"],
                },
                self.save_dir / "last.pt",
            )
            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                torch.save(
                    {
                        "model": self.model.state_dict(),
                        "epoch": epoch,
                        "val_rmse": best_rmse,
                    },
                    self.save_dir / "best.pt",
                )
                print(f"  saved best.pt (val RMSE {best_rmse:.3f}m)")
