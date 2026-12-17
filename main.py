import sys
from pathlib import Path
import torch
import yaml

from evaluate import evaluate_checkpoint, evaluate_model
from train import Train

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def loop(config):
    trainer = Train(config)

    train_files = sorted(trainer.train_root.rglob("*.h5"))
    val_files = sorted(trainer.val_root.rglob("*.h5"))
    print(
        f"train: {len(train_files)} files | val: {len(val_files)} files | "
        f"device: {trainer.device}"
    )

    val_rgbs = []
    val_depths = []
    for file in val_files:
        rgb, depth = trainer.dataloader(str(file))
        tensor_rgb, tensor_depth = trainer.tensorloader(rgb, depth)
        val_rgbs.append(tensor_rgb)
        val_depths.append(tensor_depth)
    val_rgbs = torch.stack(val_rgbs)
    val_depths = torch.stack(val_depths)
    trainer.save_dir.mkdir(parents=True, exist_ok=True)
    best_rmse = float("inf")

    for epoch in range(1, trainer.epochs + 1):
        trainer.model.train()
        loss_sum = 0.0
        steps = 0

        for start in range(0, len(train_files), trainer.batch_size):
            batch_files = train_files[start : start + trainer.batch_size]
            batch_rgbs = []
            batch_depths = []
            for file in batch_files:
                rgb, depth = trainer.dataloader(str(file))
                tensor_rgb, tensor_depth = trainer.tensorloader(rgb, depth)
                batch_rgbs.append(tensor_rgb)
                batch_depths.append(tensor_depth)
            rgb = torch.stack(batch_rgbs).to(trainer.device)
            depth = torch.stack(batch_depths).to(trainer.device)

            trainer.optimizer.zero_grad(set_to_none=True)
            pred = trainer.model(rgb)
            loss = trainer.masked_l1(pred, depth)
            loss.backward()
            trainer.optimizer.step()

            loss_sum += loss.item()
            steps += 1

        metrics = evaluate_model(
            trainer.model,
            val_rgbs,
            val_depths,
            trainer.device,
            trainer.batch_size,
            max_depth=trainer.max_depth,
        )
        train_l1 = loss_sum / max(steps, 1) * trainer.max_depth
        print(
            f"epoch {epoch:02d} | train L1 {train_l1:.3f}m | "
            f"val MAE {metrics['mae']:.3f}m RMSE {metrics['rmse']:.3f}m "
            f"absrel {metrics['absrel']:.3f} d1 {metrics['d1']:.3f}"
        )

        torch.save(
            {
                "model": trainer.model.state_dict(),
                "optimizer": trainer.optimizer.state_dict(),
                "epoch": epoch,
                "val_rmse": metrics["rmse"],
            },
            trainer.save_dir / "last.pt",
        )
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            torch.save(
                {
                    "model": trainer.model.state_dict(),
                    "epoch": epoch,
                    "val_rmse": best_rmse,
                },
                trainer.save_dir / "best.pt",
            )
            print(f"  saved best.pt (val RMSE {best_rmse:.3f}m)")


def main():
    config = load_config()
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate_checkpoint(config, sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        loop(config)


if __name__ == "__main__":
    main()
