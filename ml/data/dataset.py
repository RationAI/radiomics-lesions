"""Load whole preprocessed NIfTI scans and pack chronological MRI timelines."""

from pathlib import Path

import albumentations as A
import nibabel as nib
import numpy as np
import torch
from albumentations.core.composition import TransformsSeqType
from torch.utils.data import Dataset


CLASS_NAMES = ("healthy", "PD")
LABEL_MAP = {
    "MTS": 0,
    "KAVITA": 0,
    "SD": 0,
    "PR": 0,
    "healthy": 0,
    "PD": 1,
    "PSP": 0,
}
DEFAULT_LABEL_MAP = LABEL_MAP


class LesionDataset(Dataset):
    """One item contains a lesion's whole MRI scans, labels and scan metadata."""

    def __init__(
        self,
        records: list[dict],
        root: str | Path,
        augmentation: TransformsSeqType | None = None,
        spatial_augmentation: TransformsSeqType | None = None,
        spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.records = records
        self.root = Path(root)
        self.augmentation = A.Compose(augmentation or [], telemetry=False)
        self.spatial_augmentation = A.Compose(
            spatial_augmentation or [], telemetry=False
        )
        self.spacing_xyz = spacing_xyz

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        scans = record["scans"]
        images = []
        for scan in scans:
            image = nib.load(self.root / scan["image"])
            # NIfTI XYZ -> tensor C,Z,Y,X. Intensities are already normalized.
            data = image.get_fdata(dtype=np.float32, caching="unchanged")
            images.append(
                torch.from_numpy(np.ascontiguousarray(data.transpose(2, 1, 0)[None]))
            )

        if self.spatial_augmentation is not None:
            spatial_seed = int(torch.randint(0, 2**32, ()).item())
            images = [
                self.spatial_augmentation(volume=v, invocation_seed=spatial_seed)[
                    "volume"
                ]
                for v in images
            ]

        if self.augmentation is not None:
            images = [self.augmentation(volume=v)["volume"] for v in images]

        return {
            "images": images,
            "labels": torch.tensor([LABEL_MAP[scan["label"]] for scan in scans]),
            "sample_ids": torch.tensor(record["scan_ids"]),
            "metadata": [
                {
                    "patient_id": record["patient_id"],
                    "lesion_id": record["lesion_id"],
                    "scan_number": scan["scan_number"],
                    "scan_type": scan["scan_type"],
                    "label": scan["label"],
                    "image": scan["image"],
                }
                for scan in scans
            ],
        }


def pack_lesions(samples: list[dict]) -> dict:
    """Pack variable-size MRI scans in timeline order without radiation tokens."""
    lengths = torch.tensor([len(sample["images"]) for sample in samples])
    return {
        "images": [image for sample in samples for image in sample["images"]],
        "labels": torch.cat([sample["labels"] for sample in samples]),
        "sample_ids": torch.cat([sample["sample_ids"] for sample in samples]),
        "positions": torch.cat([torch.arange(n) for n in lengths.tolist()]),
        "lesion_ids": torch.repeat_interleave(torch.arange(len(samples)), lengths),
        "lengths": lengths,
        "metadata": [meta for sample in samples for meta in sample["metadata"]],
    }
