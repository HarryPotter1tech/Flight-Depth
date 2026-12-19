import sys
from pathlib import Path
from typing import Any

import yaml

from evaluate import Evaluate
from train import Train

CONFIG_PATH: Path = Path(__file__).resolve().parent / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def filelist(root: str | Path) -> list[Path]:
    return sorted(Path(root).rglob("*.h5"))


def main() -> None:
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
