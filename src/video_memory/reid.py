"""Person re-identification: is this the same person as before?

OSNet-AIN (Zhou et al., "Learning Generalisable Omni-Scale Representations for Person
Re-Identification", TPAMI 2021, arXiv:1910.06827), trained on MSMT17. Only the inference graph
is written out here; the weights are the authors' own (MIT licence, 17 MB, downloaded once).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn

REPO = "kaiyangzhou/osnet"
WEIGHTS = "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DIMENSIONS = 512


class _Conv(nn.Module):
    """Convolution, normalisation and (optionally) ReLU."""

    def __init__(self, inputs, outputs, kernel=1, stride=1, padding=0, norm=nn.BatchNorm2d, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, kernel, stride, padding, bias=False)
        self.bn = norm(outputs) if norm else None
        self.relu = relu

    def forward(self, x):
        x = self.conv(x)
        x = x if self.bn is None else self.bn(x)
        return torch.relu(x) if self.relu else x


class _LightConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        return torch.relu(self.bn(self.conv2(self.conv1(x))))


class _Stream(nn.Module):
    def __init__(self, channels, depth):
        super().__init__()
        self.layers = nn.Sequential(*[_LightConv(channels) for _ in range(depth)])

    def forward(self, x):
        return self.layers(x)


class _Gate(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, channels // reduction, 1)
        self.fc2 = nn.Conv2d(channels // reduction, channels, 1)

    def forward(self, x):
        weight = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.fc2(torch.relu(self.fc1(weight))))


class _Block(nn.Module):
    def __init__(self, inputs, outputs, instance_norm):
        super().__init__()
        middle = outputs // 4
        self.conv1 = _Conv(inputs, middle)
        self.conv2 = nn.ModuleList(_Stream(middle, depth) for depth in range(1, 5))
        self.gate = _Gate(middle)
        self.conv3 = _Conv(middle, outputs, norm=None if instance_norm else nn.BatchNorm2d, relu=False)
        self.downsample = _Conv(inputs, outputs, relu=False) if inputs != outputs else None
        self.IN = nn.InstanceNorm2d(outputs, affine=True) if instance_norm else None

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        middle = self.conv1(x)
        out = self.conv3(sum(self.gate(stream(middle)) for stream in self.conv2))
        if self.IN is not None:
            out = self.IN(out)
        return torch.relu(out + identity)


class OSNetAIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = _Conv(3, 64, 7, 2, 3, norm=lambda n: nn.InstanceNorm2d(n, affine=True))
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.conv2 = nn.Sequential(_Block(64, 256, True), _Block(256, 256, True))
        self.pool2 = nn.Sequential(_Conv(256, 256), nn.AvgPool2d(2, 2))
        self.conv3 = nn.Sequential(_Block(256, 384, False), _Block(384, 384, True))
        self.pool3 = nn.Sequential(_Conv(384, 384), nn.AvgPool2d(2, 2))
        self.conv4 = nn.Sequential(_Block(384, 512, True), _Block(512, 512, False))
        self.conv5 = _Conv(512, 512)
        self.fc = nn.Sequential(nn.Linear(512, DIMENSIONS), nn.BatchNorm1d(DIMENSIONS), nn.ReLU())

    def forward(self, x):
        x = self.pool2(self.conv2(self.maxpool(self.conv1(x))))
        x = self.conv5(self.conv4(self.pool3(self.conv3(x))))
        return self.fc(x.mean((2, 3)))


class PersonReID:
    def __init__(self, device=None):
        from huggingface_hub import hf_hub_download

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(hf_hub_download(REPO, WEIGHTS), map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
        self.model = OSNetAIN()
        self.model.load_state_dict(state)  # strict: any mismatch with the authors' layout fails here
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def encode(self, crops, batch=64):
        """Unit vectors for BGR person crops."""
        out = np.zeros((len(crops), DIMENSIONS), dtype=np.float32)
        for start in range(0, len(crops), batch):
            rows = [cv2.cvtColor(cv2.resize(c, (128, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    for c in crops[start:start + batch]]
            x = torch.from_numpy(np.stack(rows)).to(self.device).permute(0, 3, 1, 2).float() / 255
            x = (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(STD).view(1, 3, 1, 1)
            vectors = torch.nn.functional.normalize(self.model(x), dim=1)
            out[start:start + batch] = vectors.cpu().numpy()
        return out
