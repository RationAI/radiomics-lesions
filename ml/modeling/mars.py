"""Official MARS Swin-B encoder with strict pretrained checkpoint loading.

Architecture: https://github.com/zqiuak/MARS/blob/main/main/model/model_ft.py
The released weights contain the SwinUNETR v2 encoder, without a task decoder.
Inputs retain the project's offline normalization; pretraining cache preparation
is not fully published by MARS.
"""

import hashlib
import tempfile
from pathlib import Path

import gdown
import torch
from monai.networks.nets.swin_unetr import PatchMerging, SwinTransformer
from torch import Tensor, nn
from torch.nn import functional as F


WEIGHTS_ID = "1__lWJfBaCSQqkyPvxpQqK-MWH_d__bWz"
WEIGHTS_SHA256 = "88388a59d92935a15d30bd41c0e9dbece99ba78db73cb374d44290fd6566ccc3"


class MARSPatchMerging(PatchMerging):
    """Preserve MONAI 1.4's 3D merging, including its repeated voxel offsets.

    MONAI 1.5 corrected those offsets. MARS was trained with the old operation;
    using the corrected one changes its features despite identical tensor shapes.
    Reference: Project-MONAI/MONAI 1.4.0, monai/networks/nets/swin_unetr.py.
    MONAI code is Copyright (c) MONAI Consortium, Apache-2.0 licensed:
    https://github.com/Project-MONAI/MONAI/blob/1.4.0/LICENSE
    """

    def forward(self, x: Tensor) -> Tensor:
        _, depth, height, width, _ = x.shape
        x = F.pad(x, (0, 0, 0, width % 2, 0, height % 2, 0, depth % 2))
        offsets = (
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (0, 1, 0),
            (0, 0, 1),
            (1, 1, 1),
        )
        merged = torch.cat([x[:, d::2, h::2, w::2, :] for d, h, w in offsets], -1)
        return self.reduction(self.norm(merged))


def download_pretrained() -> Path:
    """Cache and verify the official checkpoint linked by the MARS README."""
    directory = Path(torch.hub.get_dir()) / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "mars-swin-b.pt"
    if not path.is_file():
        with tempfile.NamedTemporaryFile(
            dir=directory, suffix=".pt", delete=False
        ) as f:
            temporary = Path(f.name)
        try:
            result = gdown.download(id=WEIGHTS_ID, output=str(temporary), quiet=False)
            if result is None:
                raise RuntimeError(
                    "MARS download failed. Download the official weights and set "
                    "model.encoder_checkpoint=/path/to/MARS.pt."
                )
            verify_checkpoint(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    verify_checkpoint(path)
    return path


def verify_checkpoint(path: Path) -> None:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(f"Official MARS checkpoint checksum mismatch: {path}")


class MARS(nn.Module):
    """Single-channel Swin-B v2; pool the final spatial features per MRI scan."""

    embed_dim = 768
    input_multiple = 32

    def __init__(self, use_checkpoint: bool = True) -> None:
        super().__init__()
        self.swinViT = SwinTransformer(
            in_chans=1,
            embed_dim=48,
            window_size=(7, 7, 7),
            patch_size=(2, 2, 2),
            depths=(2, 2, 2, 2),
            num_heads=(3, 6, 12, 24),
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=nn.LayerNorm,
            spatial_dims=3,
            downsample=MARSPatchMerging,
            use_v2=True,
            use_checkpoint=use_checkpoint,
        )

    def forward_features(self, x: Tensor) -> list[Tensor]:
        """Return five normalized feature maps, at strides 2, 4, 8, 16, 32."""
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError("MARS expects [B, 1, D, H, W] MRI inputs.")
        if any(size < 32 or size % 32 for size in x.shape[2:]):
            raise ValueError(
                "MARS spatial dimensions must be positive multiples of 32."
            )
        return self.swinViT(x, normalize=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_features(x)[-1].mean(dim=(2, 3, 4))

    def load_pretrained(self, checkpoint_path: str | Path | None = None) -> str:
        """Load every encoder tensor, rejecting missing or incompatible weights."""
        path = Path(checkpoint_path) if checkpoint_path else download_pretrained()
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state = payload.get("state_dict", payload)
        # The official release uses swinViT.*. Accept DDP-prefixed releases too.
        state = {key.removeprefix("module."): value for key, value in state.items()}
        encoder = {
            key.removeprefix("swinViT."): value
            for key, value in state.items()
            if key.startswith("swinViT.")
        }
        self.swinViT.load_state_dict(encoder, strict=True)
        return str(path)
