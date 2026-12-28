"""Embed every lesion crop with frozen pretrained encoders.

aurora  3D U-Net trained to segment brain metastases on T1c (BrainLes AURORA)
dinov3d self-supervised ViT-B/16 trained on brain MRI (huggingbrain/Dinov3d-Neuro)
fmcib   self-supervised ResNet50x2 trained on lesion crops, but CT (AIM-Harvard)
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from monai.networks.nets import BasicUNet, resnet50
from timeline import OUT
from torch.nn import functional as F


sys.path.insert(0, str(Path(__file__).parents[1]))
AURORA = "https://zenodo.org/records/10557069/files/t1c-o_best.tar?download=1"
FMCIB = "https://zenodo.org/records/10528450/files/model_weights.torch?download=1"


def checkpoint(url, name):
    return torch.hub.load_state_dict_from_url(
        url, file_name=name, map_location="cpu", weights_only=True
    )


def unit(z):
    """Map head z-scores (background about -1.5, brightest 0.5% about 4) to [0, 1]."""
    return ((z + 1.5) / 5.5).clamp(0, 1)


def zoom_to_lesion(image, mask, size=96, factor=3, fixed_mm=None):
    """Resample so the field of view is 3x the lesion extent (24-80 mm).

    AURORA misses lesions below 0.5 ml at 1 mm (median Dice 0) but finds many of them
    once enlarged. The choice was made on mask overlap only, never on outcomes.
    """
    images, masks = [], []
    for x, m in zip(image, mask):
        points = torch.nonzero(m[0] > 0.5)
        extent = (points.amax(0) - points.amin(0) + 1).max() * 0.5 if len(points) else 8
        fraction = (factor * float(extent) / 80) if len(points) else 0.3
        fraction = fixed_mm / 80 if fixed_mm else min(max(fraction, 0.3), 1.0)
        theta = torch.eye(3, 4, device=x.device)[None] * fraction
        grid = F.affine_grid(theta, (1, 1, size, size, size), align_corners=False)
        images.append(F.grid_sample(x[None], grid, align_corners=False))
        masks.append(F.grid_sample(m[None], grid, align_corners=False))
    return torch.cat(images), torch.cat(masks)


def pool(features, mask):
    """Mean of a feature map weighted by lesion occupancy, and over the crop."""
    weight = F.adaptive_avg_pool3d(mask, features.shape[2:])
    inside = (features * weight).sum((2, 3, 4)) / weight.sum((2, 3, 4))
    return torch.cat([inside, features.mean((2, 3, 4))], 1)


class Aurora:
    factor = 3  # field of view relative to the lesion extent
    fixed_mm = None  # or a fixed field of view, for the resizing control

    def __init__(self):
        self.net = BasicUNet(
            spatial_dims=3, in_channels=1, out_channels=2,
            features=(32, 32, 64, 128, 256, 32), dropout=0.1, act="mish",
        )
        state = checkpoint(AURORA, "aurora_t1c-o_best.tar")["model_state"]
        self.net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        self.net.cuda().eval()

    def __call__(self, image, mask):
        image, mask = zoom_to_lesion(image, mask, factor=self.factor, fixed_mm=self.fixed_mm)
        n, x = self.net, unit(image)
        x0 = n.conv_0(x)
        x1 = n.down_1(x0)
        x2 = n.down_2(x1)
        x3 = n.down_3(x2)
        x4 = n.down_4(x3)
        u = n.upcat_1(n.upcat_2(n.upcat_3(n.upcat_4(x4, x3), x2), x1), x0)
        found = n.final_conv(u).sigmoid()[:, 1:] > 0.5  # enhancing lesion
        truth = mask > 0.5
        # Overlap near the lesion: skull is not stripped, so remote false positives occur.
        found &= F.max_pool3d(mask, 21, 1, 10) > 0.5
        dims = (1, 2, 3, 4)
        self.dice = 2 * (found & truth).sum(dims) / (found.sum(dims) + truth.sum(dims))
        return torch.cat([pool(x3, mask), pool(x4, mask)], 1)


class Dino:
    def __init__(self):
        from ml.modeling.dinov3d import DinoV3D

        self.net = DinoV3D()
        self.net.load_pretrained()  # strict
        self.net.cuda().eval()

    def __call__(self, image, mask):
        out = self.net.forward_features(image)
        side = image.shape[2] // 16
        tokens = out["x_norm_patchtokens"].transpose(1, 2).unflatten(2, (side,) * 3)
        return torch.cat([out["x_norm_clstoken"], pool(tokens, mask)[:, :792]], 1)


class Fmcib:
    def __init__(self):
        self.net = resnet50(
            pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2,
            feed_forward=False, bias_downsample=True,
        )
        self.net.load_state_dict(checkpoint(FMCIB, "fmcib_model_weights.torch")["trunk_state_dict"])
        self.net.cuda().eval()

    def __call__(self, image, mask):
        x = unit(image)[:, :, 15:65, 15:65, 15:65]
        # RAS -> LPS, then (z, y, x) as in the published pipeline.
        return self.net(x.flip(2, 3).permute(0, 1, 4, 3, 2))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="*", default=["aurora", "dinov3d", "fmcib"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    files = sorted((OUT / "crops").glob("*.npz"))[: args.limit]
    models = {n: {"aurora": Aurora, "dinov3d": Dino, "fmcib": Fmcib}[n]() for n in args.encoders}
    vectors, dice = {n: [] for n in models}, []

    def read(file):
        with np.load(file) as crop:
            return crop["image"].astype(np.float32), crop["mask"].astype(np.float32)

    with ThreadPoolExecutor(8) as threads:
        for start in range(0, len(files), 8):
            batch = list(threads.map(read, files[start : start + 8]))
            image, mask = (torch.from_numpy(np.stack(x))[:, None].cuda() for x in zip(*batch))
            # AURORA zooms itself; the others get 1 mm, the spacing they were trained at.
            coarse = F.avg_pool3d(image, 2), F.avg_pool3d(mask, 2)
            for name, model in models.items():
                inputs = (image, mask) if name == "aurora" else coarse
                vectors[name].append(model(*inputs).float().cpu())
            if "aurora" in models:
                dice += models["aurora"].dice.tolist()
    for name, parts in vectors.items():
        x = torch.cat(parts).numpy()
        if not np.isfinite(x).all():
            raise ValueError(f"{name}: non-finite embeddings")
        print(name, x.shape, "mean feature std", x.std(0).mean())
        if args.limit is None:
            np.savez_compressed(OUT / f"embeddings_{name}.npz", key=[f.stem for f in files], x=x, **({'dice': dice} if name == 'aurora' else {}))
    if dice:
        d = np.array(dice)
        print("AURORA Dice vs lesion mask : median", np.median(d), "share>0.5", (d > 0.5).mean())


if __name__ == "__main__":
    main()
