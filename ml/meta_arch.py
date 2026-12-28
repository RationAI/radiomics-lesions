from typing import Any

import lightning
import torch
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from timm.scheduler.cosine_lr import CosineLRScheduler
from torch import Tensor, nn
from torch.nn import functional as F

from ml.data.dataset import CLASS_NAMES
from ml.metrics import ScanClassificationMetrics
from ml.modeling.dinov3d import DinoV3D
from ml.modeling.mars import MARS
from ml.modeling.temporal import PackedCausalTransformer


class MetaArch(lightning.LightningModule):
    def __init__(
        self,
        dim: int = 256,
        heads: int = 8,
        layers: int = 3,
        dropout: float = 0.1,
        warmup_epochs: int = 30,
        backbone_name: str = "mars",
        encoder_checkpoint: str | None = None,
        encoder_use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.dim = dim
        self.warmup_epochs = warmup_epochs
        self.register_buffer("class_weights", torch.tensor([1.0, 2.0]))
        self.encoder_checkpoint = encoder_checkpoint
        self._backbone_loaded = False
        if backbone_name == "mars":
            self.backbone = MARS(use_checkpoint=encoder_use_checkpoint).eval()
        elif backbone_name == "dinov3d":
            self.backbone = DinoV3D().eval()
        else:
            raise ValueError(f"Unknown MRI backbone: {backbone_name!r}")
        self.input_multiple = self.backbone.input_multiple
        self.proj = nn.Sequential(nn.Linear(self.backbone.embed_dim, dim))
        self.temporal = PackedCausalTransformer(
            dim, heads, layers, dropout, num_classes=len(CLASS_NAMES)
        )

        self.val_metrics = ScanClassificationMetrics(num_classes=len(CLASS_NAMES))

    def forward(self, batch: dict) -> Tensor:
        """Encode whole MRI volumes and classify each scan within its timeline."""
        embeddings = []
        for image in batch["images"]:
            padding = [
                value
                for size in reversed(image.shape[1:])
                for value in (0, (-size) % self.input_multiple)
            ]
            embeddings.append(self.backbone(F.pad(image, padding).unsqueeze(0)))
        mri = self.proj(torch.cat(embeddings))

        return self.temporal(mri, batch["lesion_ids"], batch["positions"])

    def _load_backbone(self) -> None:
        if not self._backbone_loaded:
            self.backbone.load_pretrained(self.encoder_checkpoint)
            self._backbone_loaded = True

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # Lightning restores the complete backbone before the stage-start hooks.
        self._backbone_loaded = True

    def on_fit_start(self) -> None:
        self._load_backbone()

    def on_validation_start(self) -> None:
        self._load_backbone()

    def on_test_start(self) -> None:
        self._load_backbone()

    def on_predict_start(self) -> None:
        self._load_backbone()

    def training_step(self, batch: dict) -> Tensor:
        logits = self(batch)
        loss = F.cross_entropy(logits, batch["labels"], weight=self.class_weights)
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["labels"]),
        )
        return loss

    def validation_step(self, batch: dict) -> None:
        logits = self(batch)
        self.val_metrics.update(logits, batch["labels"], batch["sample_ids"])

    def on_validation_epoch_end(self) -> None:
        values = self.val_metrics.compute()
        self.log_dict(
            {
                f"validation/{key}": values[key]
                for key in ("loss", "accuracy", "macro_f1", "balanced_accuracy")
            },
            prog_bar=True,
        )
        self.log_dict(
            {
                f"validation/{metric}/{class_name}": values[metric][index]
                for metric in ("precision", "recall")
                for index, class_name in enumerate(CLASS_NAMES)
            },
            on_step=False,
            on_epoch=True,
        )
        self.val_metrics.reset()

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=1e-4 / self.trainer.accumulate_grad_batches,
            weight_decay=1e-4,
        )

        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=self.trainer.max_epochs,
            lr_min=1e-6 / self.trainer.accumulate_grad_batches,
            warmup_lr_init=1e-7 / self.trainer.accumulate_grad_batches,
            warmup_t=self.warmup_epochs,
        )
        return [optimizer], [scheduler]

    def lr_scheduler_step(
        self, scheduler: CosineLRScheduler, metric: Any | None
    ) -> None:
        scheduler.step(epoch=self.current_epoch)
