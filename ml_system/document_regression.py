"""Local grayscale regression. Never supply page identity or absolute coordinates to the model."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch import nn


def values(path):
    with Image.open(path) as src:
        return np.asarray(src.convert("L"), dtype=np.float32) / 255.0


def inputs(x):
    """Estimate local paper intensity by a soft exclusion of dark strokes."""
    if x.ndim != 2 or not np.isfinite(x).all() or x.max() > 1 or x.min() < 0:
        raise ValueError("Expected finite 2D grayscale values in [0,1]")
    weight = np.clip((x-.48)*6, 0, 1)
    mass = gaussian_filter(weight, sigma=4)
    paper = np.divide(gaussian_filter(weight*x, sigma=4), mass, where=mass > .01,
                      out=gaussian_filter(x, sigma=4))
    return np.stack((x, paper)).astype(np.float32)


def local_control(features):
    return np.clip(1 + 1.25*(features[0]-features[1]), 0, 1)


class Residual(nn.Module):
    """A fixed-size 11 by 11 predictor with an optional local illumination channel."""

    def __init__(self, context):
        super().__init__()
        self.context = context
        layers = []
        for i in range(4):
            layers.extend((nn.Conv2d(2 if i == 0 else 16, 16, 3, padding=1), nn.ReLU()))
        self.net = nn.Sequential(*layers, nn.Conv2d(16, 1, 3, padding=1))

    def forward(self, features):
        raw, paper = features.split(1, dim=1)
        ref = paper - .80 if self.context else torch.zeros_like(raw)
        return raw + self.net(torch.cat((raw-.80, ref), dim=1))


def train(pages, seed, context, steps):
    """Matched initial weights, crop sequence and updates for either channel choice."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Residual(context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=.0002)
    batch = np.empty((12, 3, 32, 32), dtype=np.float32)
    for _ in range(steps):
        for i in range(len(batch)):
            page = pages[rng.integers(len(pages))]
            y = rng.integers(page.shape[1]-31)
            x = rng.integers(page.shape[2]-31)
            batch[i] = page[:, y:y+32, x:x+32]
        tensor = torch.from_numpy(batch)
        optimizer.zero_grad(set_to_none=True)
        error = model(tensor[:, :2]) - tensor[:, 2:]
        loss = error[:, :, 5:-5, 5:-5].square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Divergent pixel regression")
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def predict(model, x):
    features = torch.from_numpy(x)[None]
    padded = nn.functional.pad(features, (5, 5, 5, 5), mode="replicate")
    pred = model(padded)[0, 0, 5:-5, 5:-5].clamp(0, 1).numpy()
    if pred.shape != x.shape[1:] or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction")
    return pred


def save(model, path):
    with Path(path).open("xb") as file:
        np.savez(file, **{k: v.detach().numpy() for k, v in model.state_dict().items()})


def load(path, context):
    model = Residual(context)
    with np.load(path, allow_pickle=False) as arrays:
        model.load_state_dict({k: torch.from_numpy(arrays[k]) for k in arrays})
    return model.eval()
