import json
from pathlib import Path

import lightning as L
import numpy as np
import torch
from albumentations.core.composition import TransformsSeqType
from torch.utils.data import DataLoader, RandomSampler

from ml.data.dataset import CLASS_NAMES, DEFAULT_LABEL_MAP, LesionDataset, pack_lesions
from ml.data.sampling import StratifiedLesionBatchSampler


def read_manifest(path: str | Path) -> tuple[dict, list[dict]]:
    """Flatten the manifest into lesions with stable IDs for each MRI scan."""
    manifest = json.loads(Path(path).read_text())
    records = []
    next_scan_id = 0
    for patient in manifest["patients"]:
        for lesion in patient["lesions"]:
            scans = sorted(lesion["scans"], key=lambda scan: scan["scan_number"])
            records.append(
                {
                    "patient_id": patient["patient_id"],
                    "lesion_id": lesion["lesion_id"],
                    "scans": scans,
                    "scan_ids": list(range(next_scan_id, next_scan_id + len(scans))),
                }
            )
            next_scan_id += len(scans)
    return manifest, records


class DataModule(L.LightningDataModule):
    def __init__(
        self,
        manifest: str
        | Path = "/mnt/projects/radiomics/isotropic_scans_1mm/manifest.json",
        batch_size: int = 2,
        num_workers: int = 4,
        train_augmentation: TransformsSeqType | None = None,
        train_spatial_augmentation: TransformsSeqType | None = None,
    ) -> None:
        super().__init__()
        self.manifest = manifest
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_augmentation = train_augmentation
        self.train_spatial_augmentation = train_spatial_augmentation
        self.label_map = DEFAULT_LABEL_MAP

    def setup(self, stage: str | None = None) -> None:
        manifest, self.records = read_manifest(self.manifest)

        patients = sorted({r["patient_id"] for r in self.records})
        order = np.random.permutation(patients).tolist()
        n_train = int(0.8 * len(order))

        root = Path(manifest["dataset_root"])
        self.train_dataset = LesionDataset(
            [r for r in self.records if r["patient_id"] in order[:n_train]],
            root,
            augmentation=self.train_augmentation,
            spatial_augmentation=self.train_spatial_augmentation,
            spacing_xyz=tuple(manifest["preprocessing"]["spacing_mm"]),
        )

        self.val_dataset = LesionDataset(
            [r for r in self.records if r["patient_id"] in order[n_train:]],
            root,
            spacing_xyz=tuple(manifest["preprocessing"]["spacing_mm"]),
        )

    def train_dataloader(self) -> DataLoader:
        labels = [
            self.label_map[s["label"]]
            for r in self.train_dataset.records
            for s in r["scans"]
            if self.label_map[s["label"]] >= 0
        ]
        class_counts = torch.bincount(
            torch.tensor(labels, dtype=torch.long), minlength=len(CLASS_NAMES)
        )

        return DataLoader(
            self.train_dataset,
            batch_sampler=StratifiedLesionBatchSampler(
                RandomSampler(self.train_dataset),
                batch_size=self.batch_size,
                drop_last=False,
                class_counts=class_counts,
            ),
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=pack_lesions,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=pack_lesions,
        )
