from pathlib import Path
from typing import Any

import albumentations as alb
import torch
import torchvision.transforms as transforms

from dataloader import Dataloader
from evaluate import Evaluate
from main import progress
from model_fastdepth import DepthModel


class Train:
    save_dir: Path
    num_workers: int
    max_depth: float
    epochs: int
    batch_size: int
    lr: float
    device: str
    model: torch.nn.Module
    optimizer: torch.optim.Adam
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR

    def __init__(
        self,
        config: dict[str, Any],
        model: torch.nn.Module | None = None,
    ) -> None:
        data_cfg: dict[str, Any] = config["data"]
        train_cfg: dict[str, Any] = config["train"]

        self.save_dir = Path(data_cfg["save_dir"])
        self.num_workers = int(data_cfg.get("num_workers", 4))
        self.max_depth = float(train_cfg["max_depth"])
        self.epochs = int(train_cfg["epochs"])
        self.batch_size = int(train_cfg["batch_size"])
        self.lr = float(train_cfg["lr"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = (model if model is not None else DepthModel()).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.epochs,
            eta_min=1e-6,
        )

    @staticmethod
    def dataenhance() -> alb.Compose:
        return alb.Compose(
            [
                alb.Resize(height=224, width=224),
                alb.HorizontalFlip(p=0.5),
                alb.RandomBrightnessContrast(p=0.2),
                alb.HueSaturationValue(p=0.2),
            ],
            additional_targets={"depth": "mask"},
        )

    @staticmethod
    def dataeval() -> alb.Compose:
        return alb.Compose(
            [
                alb.Resize(height=224, width=224),
            ],
            additional_targets={"depth": "mask"},
        )

    @staticmethod
    def rgbnormalizer() -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.ToTensor(),
            ]
        )

    def masked_l1(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mask: torch.Tensor = target > 0
        return ((pred - target).abs() * mask).sum() / mask.sum().clamp_min(1)

    def resume(self) -> tuple[int, float]:
        last_path: Path = self.save_dir / "last.pt"
        if not last_path.exists():
            return 1, float("inf")

        ckpt: dict[str, Any] = torch.load(
            last_path, map_location=self.device, weights_only=True
        )
        best: dict[str, Any] = torch.load(
            self.save_dir / "best.pt", map_location="cpu", weights_only=True
        )
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])

        epoch: int = int(ckpt["epoch"])
        for _ in range(epoch):
            self.scheduler.step()
        best_rmse: float = float(best["val_rmse"])
        print(
            f"resume {last_path} | epoch {epoch} | "
            f"best RMSE {best_rmse:.3f}m | next epoch {epoch + 1}",
            flush=True,
        )
        return epoch + 1, best_rmse

    def savecheckpoint(self, name: str, state: dict[str, Any]) -> None:
        path: Path = self.save_dir / name
        temp: Path = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, temp)
        temp.replace(path)

    def loop(
        self,
        train_files: list[Path],
        val_files: list[Path],
    ) -> None:
        transform: alb.Compose = self.dataenhance()
        evaltransform: alb.Compose = self.dataeval()
        rgbnorm: transforms.Compose = self.rgbnormalizer()

        print(
            f"train: {len(train_files)} files | val: {len(val_files)} files | "
            f"device: {self.device}"
        )

        self.save_dir.mkdir(parents=True, exist_ok=True)
        start_epoch: int
        best_rmse: float
        start_epoch, best_rmse = self.resume()

        train_loader: Dataloader = Dataloader(
            train_files,
            transform,
            rgbnorm,
            self.max_depth,
            self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
        )
        val_loader: Dataloader = Dataloader(
            val_files,
            evaltransform,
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

        epoch: int
        for epoch in range(start_epoch, self.epochs + 1):
            self.model.train()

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

                progress(
                    epoch,
                    self.epochs,
                    train_loader,
                    loss=loss,
                    max_depth=self.max_depth,
                )

            self.scheduler.step()
            metrics: dict[str, float] = Evaluate.evaluate_model(
                self.model,
                val_rgbs,
                val_depths,
                self.device,
                self.batch_size,
                max_depth=self.max_depth,
            )
            saved_best: bool = metrics["rmse"] < best_rmse
            if saved_best:
                best_rmse = metrics["rmse"]
                self.savecheckpoint(
                    "best.pt",
                    {
                        "model": self.model.state_dict(),
                        "epoch": epoch,
                        "val_rmse": best_rmse,
                    },
                )
            self.savecheckpoint(
                "last.pt",
                {
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "epoch": epoch,
                    "val_rmse": metrics["rmse"],
                },
            )

            progress(
                epoch,
                self.epochs,
                train_loader,
                metrics=metrics,
                saved_best=saved_best,
            )
