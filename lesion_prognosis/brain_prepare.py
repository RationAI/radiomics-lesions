"""Skull strip (SynthStrip), correct bias (N4) and z-score inside the brain."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from brain_resample import BRAIN
from scipy import ndimage as ndi
from torch import nn


WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints" / "synthstrip.1.pt"


class Conv(nn.Module):
    def __init__(self, inputs, outputs, last=False):
        super().__init__()
        self.conv = nn.Conv3d(inputs, outputs, 3, 1, 1)
        self.last = last

    def forward(self, x):
        x = self.conv(x)
        return x if self.last else nn.functional.leaky_relu(x, 0.2)


class SynthStrip(nn.Module):
    """Signed distance to the brain border (Hoopes et al. 2022), same layer names as released."""

    def __init__(self):
        super().__init__()
        down, up = [16, 32, 64, 64, 64, 64], [64, 64, 64, 64, 64, 32]
        self.encoder, self.decoder, n = nn.ModuleList(), nn.ModuleList(), 1
        for f in down:
            self.encoder.append(nn.ModuleList([Conv(n, f), Conv(f, f)]))
            n = f
        for f, skip in zip(up, down[::-1], strict=True):
            self.decoder.append(nn.ModuleList([Conv(n, f), Conv(f, f)]))
            n = f + skip
        self.remaining = nn.ModuleList([Conv(n, 16), Conv(16, 16), Conv(16, 1, last=True)])

    def forward(self, x):
        skips = []
        for a, b in self.encoder:
            x = b(a(x))
            skips.append(x)
            x = nn.functional.max_pool3d(x, 2)
        for a, b in self.decoder:
            x = nn.functional.interpolate(b(a(x)), scale_factor=2)
            x = torch.cat([x, skips.pop()], 1)
        for layer in self.remaining:
            x = layer(x)
        return x


@torch.inference_mode()
def brain_mask(net, image):
    """RAS 1 mm volume -> brain mask, using the published conforming steps (LIA, x64, p99)."""
    x = np.ascontiguousarray(image.transpose(0, 2, 1)[::-1, ::-1])
    box = ndi.find_objects((x > 0).astype(np.uint8))[0]
    shape = [s.stop - s.start for s in box]
    target = [int(np.clip(np.ceil(n / 64) * 64, 192, 320)) for n in shape]
    pad = np.zeros(target, np.float32)
    inner = tuple(slice((t - min(t, n)) // 2, (t - min(t, n)) // 2 + min(t, n))
                  for t, n in zip(target, shape, strict=True))
    source = tuple(slice(s.start + (n - min(t, n)) // 2, s.start + (n - min(t, n)) // 2 + min(t, n))
                   for s, t, n in zip(box, target, shape, strict=True))
    pad[inner] = x[source]
    pad -= pad.min()
    pad = np.clip(pad / np.percentile(pad, 99), 0, 1)
    with torch.autocast("cuda", torch.bfloat16):
        distance = net(torch.from_numpy(pad)[None, None].cuda())[0, 0].float().cpu().numpy()
    full = np.zeros(x.shape, bool)
    full[source] = distance[inner] < 1
    labels, n = ndi.label(full)
    if n:
        full = labels == 1 + np.argmax(ndi.sum_labels(full, labels, range(1, n + 1)))
    return ndi.binary_fill_holes(full)[::-1, ::-1].transpose(0, 2, 1).copy()


def correct(name):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    with np.load(BRAIN / name) as file:
        image = file["image"].astype(np.float32)
    path = BRAIN / "prepared" / name.replace(".npz", ".npy")
    mask = np.load(BRAIN / "masks" / name.replace(".npz", ".npy"))
    volume = sitk.GetImageFromArray(np.maximum(image, 0) + 1)
    region = sitk.GetImageFromArray(mask.astype(np.uint8))
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([40, 40, 30])
    n4.Execute(sitk.Shrink(volume, [4] * 3), sitk.Shrink(region, [4] * 3))
    field = sitk.GetArrayFromImage(n4.GetLogBiasFieldAsImage(volume))
    image = image / np.exp(field)
    inside = image[mask]
    np.save(path, np.where(mask, (image - inside.mean()) / inside.std(), 0).astype(np.float16))
    return name, float(np.exp(field[mask]).std())


if __name__ == "__main__":
    for folder in ("masks", "prepared"):
        (BRAIN / folder).mkdir(exist_ok=True)
    names = sys.argv[2:] or sorted(p.name for p in BRAIN.glob("*.npz"))
    if sys.argv[1] == "strip":
        net = SynthStrip()
        net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model_state_dict"])
        net.cuda().eval()
        for name in names:
            out = BRAIN / "masks" / name.replace(".npz", ".npy")
            if out.exists():
                continue
            with np.load(BRAIN / name) as file:
                mask = brain_mask(net, file["image"])
            np.save(out, mask)
            print(name, round(mask.sum() / 1e6, 3), "litres", flush=True)
    else:
        names = [n for n in names
                 if not (BRAIN / "prepared" / n.replace(".npz", ".npy")).exists()]
        with ProcessPoolExecutor(7) as pool:
            for name, spread in pool.map(correct, names):
                print(name, round(spread, 3), flush=True)
