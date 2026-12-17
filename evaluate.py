from pathlib import Path

import torch


@torch.no_grad()
def evaluate_model(model, rgbs, depths, device, batch_size=8, max_depth=10.0):
    model.eval()
    ae_sum = 0.0
    se_sum = 0.0
    absrel_sum = 0.0
    lg10_sum = 0.0
    px_sum = 0
    d1 = d2 = d3 = 0

    for start in range(0, len(rgbs), batch_size):
        rgb = rgbs[start : start + batch_size].to(device)
        depth = depths[start : start + batch_size].to(device)
        pred = model(rgb)

        mask = depth > 0
        diff = (pred - depth).abs()
        safe_depth = depth.clamp_min(1e-6)
        safe_pred = pred.clamp_min(1e-6)

        ae_sum += (diff * mask).sum().item()
        se_sum += (diff**2 * mask).sum().item()
        absrel_sum += (diff / safe_depth * mask).sum().item()
        lg10_sum += (
            (torch.log10(safe_pred) - torch.log10(safe_depth)).abs() * mask
        ).sum().item()

        ratio = torch.maximum(safe_pred / safe_depth, safe_depth / safe_pred)
        d1 += int(((ratio < 1.25) & mask).sum().item())
        d2 += int(((ratio < 1.25**2) & mask).sum().item())
        d3 += int(((ratio < 1.25**3) & mask).sum().item())
        px_sum += int(mask.sum().item())

    px = max(px_sum, 1)
    return {
        "mae": ae_sum / px * max_depth,
        "rmse": (se_sum / px) ** 0.5 * max_depth,
        "absrel": absrel_sum / px,
        "lg10": lg10_sum / px,
        "d1": d1 / px,
        "d2": d2 / px,
        "d3": d3 / px,
    }


def evaluate_checkpoint(config, ckpt_path=None):
    from train import Train

    runner = Train(config)
    ckpt_path = Path(ckpt_path) if ckpt_path else runner.save_dir / "best.pt"

    ckpt = torch.load(ckpt_path, map_location=runner.device, weights_only=True)
    runner.model.load_state_dict(ckpt["model"])
    print(f"loaded {ckpt_path} (epoch {ckpt.get('epoch')})")

    val_files = sorted(runner.val_root.rglob("*.h5"))
    val_rgbs = []
    val_depths = []
    for file in val_files:
        rgb, depth = runner.dataloader(str(file))
        tensor_rgb, tensor_depth = runner.tensorloader(rgb, depth)
        val_rgbs.append(tensor_rgb)
        val_depths.append(tensor_depth)
    val_rgbs = torch.stack(val_rgbs)
    val_depths = torch.stack(val_depths)
    metrics = evaluate_model(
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
