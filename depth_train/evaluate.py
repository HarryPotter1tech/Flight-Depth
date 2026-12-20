from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch

from dataloader import Dataloader
from model_fastdepth import DepthModel

if TYPE_CHECKING:
    from train import Train


class Evaluate:
    runner: Train

    def __init__(self, config: dict[str, Any]) -> None:
        from train import Train

        self.runner = Train(config)

    @staticmethod
    def loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mask: torch.Tensor = target > 0
        total: torch.Tensor = pred.new_zeros(())
        pred_image: torch.Tensor
        target_image: torch.Tensor
        mask_image: torch.Tensor
        for pred_image, target_image, mask_image in zip(pred, target, mask):
            predvalues: torch.Tensor = pred_image[mask_image]
            targetvalues: torch.Tensor = target_image[mask_image]
            predrel: torch.Tensor = predvalues - predvalues.mean()
            targetrel: torch.Tensor = targetvalues - targetvalues.mean()
            scale: torch.Tensor = targetrel.abs().mean().clamp_min(
                torch.finfo(pred.dtype).eps
            )
            total = total + ((predrel - targetrel).abs() / scale).mean()

        return total / pred.shape[0]

    @staticmethod
    @torch.no_grad()
    def evaluate_model(
        model: DepthModel,
        rgbs: torch.Tensor,
        depths: torch.Tensor,
        device: str,
        batch_size: int = 8,
    ) -> dict[str, float]:
        model.eval()
        rel_sum: float = 0.0
        count: int = 0

        for start in range(0, len(rgbs), batch_size):
            rgb: torch.Tensor = rgbs[start : start + batch_size].to(device)
            depth: torch.Tensor = depths[start : start + batch_size].to(device)
            pred: torch.Tensor = model(rgb)
            rel_sum += float(Evaluate.loss(pred, depth).item()) * len(rgb)
            count += len(rgb)

        return {"rel": rel_sum / max(count, 1)}

    @staticmethod
    @torch.no_grad()
    def visualize(
        model: DepthModel,
        rgbs: torch.Tensor,
        depths: torch.Tensor,
        device: str,
        save_dir: Path,
        epoch: int,
        sample_count: int = 5,
    ) -> Path:
        model.eval()
        count: int = min(sample_count, len(rgbs))
        indices: list[int] = random.sample(range(len(rgbs)), count)
        selected_rgbs: torch.Tensor = torch.stack(
            [rgbs[index] for index in indices]
        ).to(device)
        preds: torch.Tensor = model(selected_rgbs).cpu()
        rows: list[np.ndarray] = []

        index: int
        offset: int
        for offset, index in enumerate(indices):
            rgb: np.ndarray = rgbs[index].permute(1, 2, 0).cpu().numpy()
            target: np.ndarray = depths[index, 0].cpu().numpy()
            pred: np.ndarray = preds[offset, 0].numpy()
            vmax: float = max(
                float(target.max()),
                float(pred.max()),
                float(np.finfo(np.float32).eps),
            )
            target_norm: np.ndarray = np.clip(target / vmax, 0.0, 1.0)
            pred_norm: np.ndarray = np.clip(pred / vmax, 0.0, 1.0)
            rgb_bgr: np.ndarray = cv2.cvtColor(
                np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8),
                cv2.COLOR_RGB2BGR,
            )
            target_bgr: np.ndarray = cv2.applyColorMap(
                (target_norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO
            )
            pred_bgr: np.ndarray = cv2.applyColorMap(
                (pred_norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO
            )
            tile: np.ndarray
            label: str
            for tile, label in (
                (rgb_bgr, "RGB"),
                (target_bgr, "GT"),
                (pred_bgr, "Pred"),
            ):
                cv2.putText(
                    tile,
                    label,
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    tile,
                    label,
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            rows.append(np.hstack((rgb_bgr, target_bgr, pred_bgr)))

        output_dir: Path = save_dir / "predictions"
        output_dir.mkdir(parents=True, exist_ok=True)
        path: Path = output_dir / f"epoch_{epoch:03d}.png"
        cv2.imwrite(str(path), np.vstack(rows))
        return path

    def run(
        self,
        val_files: list[Path],
        ckpt_path: str | Path | None = None,
    ) -> dict[str, float]:
        runner: Train = self.runner
        checkpoint: Path = Path(ckpt_path) if ckpt_path else runner.save_dir / "best.pt"

        ckpt: dict[str, Any] = torch.load(
            checkpoint, map_location=runner.device, weights_only=True
        )
        runner.model.load_state_dict(ckpt["model"])
        print(f"loaded {checkpoint} (epoch {ckpt.get('epoch')})")

        val_loader: Dataloader = Dataloader(
            val_files,
            runner.dataeval(),
            runner.rgbnormalizer(),
            runner.max_depth,
            runner.batch_size,
            num_workers=runner.num_workers,
            shuffle=False,
            persistent_workers=False,
        )
        val_rgbs: torch.Tensor
        val_depths: torch.Tensor
        val_rgbs, val_depths = val_loader.alltensors()
        metrics: dict[str, float] = Evaluate.evaluate_model(
            runner.model,
            val_rgbs,
            val_depths,
            runner.device,
            runner.batch_size,
        )
        print(f"val rel {metrics['rel']:.3f}")
        path: Path = Evaluate.visualize(
            runner.model,
            val_rgbs,
            val_depths,
            runner.device,
            runner.save_dir,
            int(ckpt.get("epoch", 0)),
        )
        print(f"saved {path}")
        return metrics
