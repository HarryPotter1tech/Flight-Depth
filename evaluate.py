from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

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
    @torch.no_grad()
    def evaluate_model(
        model: DepthModel,
        rgbs: torch.Tensor,
        depths: torch.Tensor,
        device: str,
        batch_size: int = 8,
        max_depth: float = 10.0,
    ) -> dict[str, float]:
        model.eval()
        ae_sum: float = 0.0
        se_sum: float = 0.0
        absrel_sum: float = 0.0
        lg10_sum: float = 0.0
        px_sum: int = 0
        d1: int = 0
        d2: int = 0
        d3: int = 0

        for start in range(0, len(rgbs), batch_size):
            rgb: torch.Tensor = rgbs[start : start + batch_size].to(device)
            depth: torch.Tensor = depths[start : start + batch_size].to(device)
            pred: torch.Tensor = model(rgb)

            mask: torch.Tensor = depth > 0
            diff: torch.Tensor = (pred - depth).abs()
            safe_depth: torch.Tensor = depth.clamp_min(1e-6)
            safe_pred: torch.Tensor = pred.clamp_min(1e-6)

            ae_sum += (diff * mask).sum().item()
            se_sum += (diff**2 * mask).sum().item()
            absrel_sum += (diff / safe_depth * mask).sum().item()
            lg10_sum += (
                ((torch.log10(safe_pred) - torch.log10(safe_depth)).abs() * mask)
                .sum()
                .item()
            )

            ratio: torch.Tensor = torch.maximum(
                safe_pred / safe_depth, safe_depth / safe_pred
            )
            d1 += int(((ratio < 1.25) & mask).sum().item())
            d2 += int(((ratio < 1.25**2) & mask).sum().item())
            d3 += int(((ratio < 1.25**3) & mask).sum().item())
            px_sum += int(mask.sum().item())

        px: int = max(px_sum, 1)
        return {
            "mae": ae_sum / px * max_depth,
            "rmse": (se_sum / px) ** 0.5 * max_depth,
            "absrel": absrel_sum / px,
            "lg10": lg10_sum / px,
            "d1": d1 / px,
            "d2": d2 / px,
            "d3": d3 / px,
        }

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
            runner.dataenhance(),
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
            max_depth=runner.max_depth,
        )
        print(
            f"val MAE {metrics['mae']:.3f}m RMSE {metrics['rmse']:.3f}m "
            f"absrel {metrics['absrel']:.3f} lg10 {metrics['lg10']:.3f} "
            f"d1 {metrics['d1']:.3f} d2 {metrics['d2']:.3f} d3 {metrics['d3']:.3f}"
        )
        return metrics
