from functools import partial
from pathlib import Path
import random
from typing import Any, Iterator

import albumentations as alb
import h5py
import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader as TorchDataLoader, Dataset


class Dataloader:
    class DatasetStruct(Dataset):
        files: list[str]
        transform: alb.Compose
        rgbnormalizer: transforms.Compose
        max_depth: float

        def __len__(self) -> int:
            return len(self.files)

        def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
            rgb: np.ndarray
            depth: np.ndarray
            rgb, depth = Dataloader.h5load(self.files[index])
            data: dict[str, Any] = self.transform(image=rgb, depth=depth)
            return Dataloader.tensorload(
                data["image"], data["depth"], self.rgbnormalizer, self.max_depth
            )

    @staticmethod
    def h5load(data_filepath: str | Path) -> tuple[np.ndarray, np.ndarray]:
        with h5py.File(data_filepath, mode="r") as f:
            rgb: np.ndarray = np.transpose(np.asarray(f["rgb"]), (1, 2, 0))
            depth: np.ndarray = np.asarray(f["depth"], dtype=np.float32)
        return rgb, depth

    @staticmethod
    def tensorload(
        rgb: np.ndarray,
        depth: np.ndarray,
        rgbnormalizer: transforms.Compose,
        max_depth: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tensor_rgb: torch.Tensor = rgbnormalizer(rgb)
        tensor_depth: torch.Tensor = torch.from_numpy(depth).float() / max_depth
        tensor_depth = tensor_depth.unsqueeze(0)
        return tensor_rgb, tensor_depth

    @staticmethod
    def batchdataprocessor(
        items: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgbs: list[torch.Tensor] = [rgb for rgb, depth in items]
        depths: list[torch.Tensor] = [depth for rgb, depth in items]
        return torch.stack(rgbs, dim=0), torch.stack(depths, dim=0)

    @staticmethod
    def seedworker(worker_id: int, transform: alb.Compose) -> None:
        seed: int = torch.initial_seed() % (2**32)
        np.random.seed(seed)
        random.seed(seed)
        transform.set_random_seed(seed)

    def __init__(
        self,
        files: list[Path],
        transform: alb.Compose,
        rgbnormalizer: transforms.Compose,
        max_depth: float,
        batch_size: int,
        num_workers: int = 4,
        shuffle: bool = False,
        persistent_workers: bool = True,
    ) -> None:
        dataset: Dataloader.DatasetStruct = self.DatasetStruct()
        dataset.files = [str(file) for file in files]
        dataset.transform = transform
        dataset.rgbnormalizer = rgbnormalizer
        dataset.max_depth = float(max_depth)
        self.loader: TorchDataLoader = TorchDataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=persistent_workers,
            prefetch_factor=2,
            worker_init_fn=partial(Dataloader.seedworker, transform=transform),
            collate_fn=Dataloader.batchdataprocessor,
        )

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        return iter(self.loader)

    def alltensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        rgbs: list[torch.Tensor] = []
        depths: list[torch.Tensor] = []
        rgb: torch.Tensor
        depth: torch.Tensor
        for rgb, depth in self.loader:
            rgbs.append(rgb)
            depths.append(depth)
        return torch.cat(rgbs, dim=0), torch.cat(depths, dim=0)
