import sys
import time
from pathlib import Path
from typing import Any

import yaml

CONFIG_PATH: Path = Path(__file__).resolve().parent / "config.yaml"
progressstate: dict[str, Any] = {
    "epoch": 0,
    "start": 0.0,
    "steps": 0,
    "loss_sum": 0.0,
    "avg_loss": 0.0,
}


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def filelist(root: str | Path) -> list[Path]:
    return sorted(Path(root).rglob("*.h5"))


def formattime(seconds: float) -> str:
    total_seconds: int = max(0, int(seconds))
    hours: int
    minutes: int
    secs: int
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def progress(
    epoch: int,
    epochs: int,
    train_loader: Any,
    loss: Any = None,
    metrics: dict[str, float] | None = None,
    saved_best: bool = False,
) -> None:
    if metrics is not None:
        avg_loss: float = float(progressstate["avg_loss"])
        print(
            f"epoch {epoch:02d} | train rel {avg_loss:.3f} | "
            f"val rel {metrics['rel']:.3f}",
            flush=True,
        )
        if saved_best:
            print(f"  saved best.pt (val rel {metrics['rel']:.3f})", flush=True)
        progressstate["epoch"] = 0
        return

    now: float = time.perf_counter()
    if progressstate["epoch"] != epoch:
        progressstate["epoch"] = epoch
        progressstate["start"] = now
        progressstate["steps"] = 0
        progressstate["loss_sum"] = 0.0
        progressstate["avg_loss"] = 0.0

    steps: int = int(progressstate["steps"]) + 1
    progressstate["steps"] = steps

    total_steps: int = len(train_loader)
    assert loss is not None
    loss_value: float = float(loss.item())
    loss_sum: float = float(progressstate["loss_sum"]) + loss_value
    progressstate["loss_sum"] = loss_sum
    avg_loss: float = loss_sum / steps
    progressstate["avg_loss"] = avg_loss

    interval: int = 100
    if steps % interval != 0 and steps != total_steps:
        return

    elapsed: float = max(now - float(progressstate["start"]), 1e-9)
    rate: float = steps / elapsed
    eta: float = max(total_steps - steps, 0) / rate if rate > 0 else 0.0
    percent: float = steps / max(total_steps, 1) * 100.0
    print(
        f"epoch {epoch:02d}/{epochs} | "
        f"step {steps}/{total_steps} ({percent:5.1f}%) | "
        f"batch rel {loss_value:.3f} | avg rel {avg_loss:.3f} | "
        f"{rate:.2f} step/s | elapsed {formattime(elapsed)} | "
        f"ETA {formattime(eta)}",
        flush=True,
    )


def main() -> None:
    from evaluate import Evaluate
    from train import Train

    config: dict[str, Any] = load_config()
    val_files: list[Path]
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        val_files = filelist(config["data"]["val"])
        Evaluate(config).run(
            val_files,
            sys.argv[2] if len(sys.argv) > 2 else None,
        )
    else:
        train_files: list[Path] = filelist(config["data"]["train"])
        val_files = filelist(config["data"]["val"])
        Train(config).loop(train_files, val_files)


if __name__ == "__main__":
    main()
