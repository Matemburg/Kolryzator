"""Czysta implementacja PyTorch modelu DeOldify Video (ColorizeVideo_gen.pth).

Unika instalowania przestarzałego fastai==1.0.60, Pillow==9.3.0 i torch==1.11.0.
Architektura odpowiada dokładnie `DynamicUnetWide(resnet101, nf_factor=2,
blur=True, self_attention=True, norm_type=Spectral, y_range=(-3.0, 3.0))`.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm, weight_norm
from torchvision import models


def _icnr(x: torch.Tensor, scale: int = 2) -> None:
    ni, nf, h, w = x.shape
    ni2 = int(ni / (scale**2))
    k = nn.init.kaiming_normal_(torch.zeros([ni2, nf, h, w], dtype=x.dtype))
    k = k.transpose(0, 1)
    k = k.reshape(ni2, nf, -1)
    k = k.repeat(1, 1, scale**2)
    k = k.reshape([nf, ni, h, w]).transpose(0, 1)
    x.data.copy_(k)


class _SelfAttention(nn.Module):
    def __init__(self, n_channels: int):
        super().__init__()
        self.query = spectral_norm(nn.Conv1d(n_channels, n_channels // 8, 1, bias=False))
        self.key = spectral_norm(nn.Conv1d(n_channels, n_channels // 8, 1, bias=False))
        self.value = spectral_norm(nn.Conv1d(n_channels, n_channels, 1, bias=False))
        self.gamma = nn.Parameter(torch.tensor([0.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.size()
        x_flat = x.view(*size[:2], -1)
        f, g, h = self.query(x_flat), self.key(x_flat), self.value(x_flat)
        beta = F.softmax(torch.bmm(f.permute(0, 2, 1).contiguous(), g), dim=1)
        o = self.gamma * torch.bmm(h, beta) + x_flat
        return o.view(*size).contiguous()


def _conv_layer(
    ni: int,
    nf: int,
    ks: int = 3,
    stride: int = 1,
    padding: Optional[int] = None,
    use_activ: bool = True,
    self_attention: bool = False,
    extra_bn: bool = False,
) -> nn.Sequential:
    if padding is None:
        padding = (ks - 1) // 2
    bn = extra_bn
    bias = not bn
    conv = nn.Conv2d(ni, nf, kernel_size=ks, stride=stride, padding=padding, bias=bias)
    conv = spectral_norm(conv)
    layers: List[nn.Module] = [conv]
    if use_activ:
        layers.append(nn.ReLU(inplace=True))
    if bn:
        layers.append(nn.BatchNorm2d(nf))
    if self_attention:
        layers.append(_SelfAttention(nf))
    return nn.Sequential(*layers)


class _CustomPixelShuffleICNR(nn.Module):
    def __init__(self, ni: int, nf: Optional[int] = None, scale: int = 2, blur: bool = False, extra_bn: bool = False):
        super().__init__()
        nf = ni if nf is None else nf
        self.conv = _conv_layer(ni, nf * (scale**2), ks=1, use_activ=False, extra_bn=extra_bn)
        _icnr(self.conv[0].weight, scale=scale)
        self.shuf = nn.PixelShuffle(scale)
        self.pad = nn.ReplicationPad2d((1, 0, 1, 0))
        self.blur_layer = nn.AvgPool2d(2, stride=1)
        self.do_blur = blur
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shuf(self.relu(self.conv(x)))
        return self.blur_layer(self.pad(x)) if self.do_blur else x


class _PixelShuffleICNR(nn.Module):
    def __init__(self, ni: int, nf: Optional[int] = None, scale: int = 2, blur: bool = False):
        super().__init__()
        nf = ni if nf is None else nf
        conv = nn.Conv2d(ni, nf * (scale**2), kernel_size=1, stride=1, padding=0, bias=True)
        _icnr(conv.weight, scale=scale)
        conv = weight_norm(conv)
        self.conv = nn.Sequential(conv)
        self.shuf = nn.PixelShuffle(scale)
        self.pad = nn.ReplicationPad2d((1, 0, 1, 0))
        self.blur_layer = nn.AvgPool2d(2, stride=1)
        self.do_blur = blur
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shuf(self.relu(self.conv(x)))
        return self.blur_layer(self.pad(x)) if self.do_blur else x


class _Hook:
    def __init__(self, m: nn.Module):
        self.stored: Optional[torch.Tensor] = None
        self._handle = m.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, inp, out):
        self.stored = out

    def remove(self) -> None:
        self._handle.remove()


class _UnetBlockWide(nn.Module):
    def __init__(
        self,
        up_in_c: int,
        x_in_c: int,
        n_out: int,
        hook: _Hook,
        blur: bool = False,
        self_attention: bool = False,
        extra_bn: bool = True,
    ):
        super().__init__()
        self.hook = hook
        up_out = x_out = n_out // 2
        self.shuf = _CustomPixelShuffleICNR(up_in_c, up_out, blur=blur, extra_bn=extra_bn)
        self.bn = nn.BatchNorm2d(x_in_c)
        ni = up_out + x_in_c
        self.conv = _conv_layer(ni, x_out, self_attention=self_attention, extra_bn=extra_bn)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, up_in: torch.Tensor) -> torch.Tensor:
        s = self.hook.stored
        assert s is not None
        up_out = self.shuf(up_in)
        ssh = s.shape[-2:]
        if ssh != up_out.shape[-2:]:
            up_out = F.interpolate(up_out, ssh, mode="nearest")
        cat_x = self.relu(torch.cat([up_out, self.bn(s)], dim=1))
        return self.conv(cat_x)


class _MergeLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, x.orig], dim=1)  # type: ignore[attr-defined]


class _ResBlock(nn.Module):
    def __init__(self, nf: int):
        super().__init__()
        self.layers = nn.ModuleList([
            _conv_layer(nf, nf, ks=3, use_activ=True, extra_bn=False),
            _conv_layer(nf, nf, ks=3, use_activ=True, extra_bn=False),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers[1](self.layers[0](x))


class _SigmoidRange(nn.Module):
    def __init__(self, low: float, high: float):
        super().__init__()
        self.low = low
        self.high = high

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x) * (self.high - self.low) + self.low


class _SequentialEx(nn.Module):
    def __init__(self, *layers: nn.Module):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        for l in self.layers:
            if isinstance(l, _MergeLayer):
                l_in = res
                l_in.orig = x  # type: ignore[attr-defined]
                nres = l(l_in)
                delattr(l_in, "orig")
                res = nres
            else:
                res = l(res)
        return res


def _get_resnet101_body() -> nn.Sequential:
    backbone = models.resnet101(weights=None)
    return nn.Sequential(*list(backbone.children())[:-2])


def _get_sfs_idxs(sizes: List[Tuple[int, ...]]) -> List[int]:
    feature_szs = [s[-1] for s in sizes]
    sfs_idxs = list(np.where(np.array(feature_szs[:-1]) != np.array(feature_szs[1:]))[0])
    if feature_szs[0] != feature_szs[1]:
        sfs_idxs = [0] + sfs_idxs
    return sfs_idxs


class DeOldifyVideoNet(_SequentialEx):
    """DynamicUnetWide(resnet101, nf_factor=2, blur=True, self_attention=True, Spectral, y_range=(-3, 3))."""

    def __init__(self, nf_factor: int = 2, y_range: Tuple[float, float] = (-3.0, 3.0)):
        encoder = _get_resnet101_body()
        encoder.eval()
        imsize = (256, 256)
        dummy = torch.zeros(1, 3, *imsize)
        sizes: List[Tuple[int, ...]] = []
        tmp_hooks = []

        for m in encoder:
            def _cap(mod, inp, out):
                sizes.append(tuple(out.shape))
            tmp_hooks.append(m.register_forward_hook(_cap))

        with torch.no_grad():
            enc_out = encoder(dummy)
        for h in tmp_hooks:
            h.remove()

        sfs_idxs = list(reversed(_get_sfs_idxs(sizes)))
        self._hooks = [_Hook(encoder[i]) for i in sfs_idxs]
        with torch.no_grad():
            enc_out = encoder(dummy)

        nf = 512 * nf_factor
        ni = sizes[-1][1]
        middle_conv = nn.Sequential(
            _conv_layer(ni, ni * 2, extra_bn=True),
            _conv_layer(ni * 2, ni, extra_bn=True),
        ).eval()

        with torch.no_grad():
            x = middle_conv(enc_out)

        layers: List[nn.Module] = [encoder, nn.BatchNorm2d(ni), nn.ReLU(), middle_conv]

        for i, idx in enumerate(sfs_idxs):
            not_final = i != len(sfs_idxs) - 1
            up_in_c, x_in_c = int(x.shape[1]), int(sizes[idx][1])
            sa = i == len(sfs_idxs) - 3
            n_out = nf if not_final else nf // 2
            block = _UnetBlockWide(
                up_in_c,
                x_in_c,
                n_out,
                self._hooks[i],
                blur=True,
                self_attention=sa,
                extra_bn=True,
            ).eval()
            layers.append(block)
            with torch.no_grad():
                x = block(x)

        ni = x.shape[1]
        if imsize != sizes[0][-2:]:
            layers.append(_PixelShuffleICNR(ni, blur=True))
        layers.append(_MergeLayer())
        ni += 3
        layers.append(_ResBlock(ni))
        layers.append(_conv_layer(ni, 3, ks=1, use_activ=False, extra_bn=False))
        layers.append(_SigmoidRange(*y_range))
        super().__init__(*layers)

    def __del__(self):
        if hasattr(self, "_hooks"):
            for h in self._hooks:
                try:
                    h.remove()
                except Exception:
                    pass


def _remap_fastai_state_dict(sd: dict) -> dict:
    """Mapuje nazwy kluczy z checkpointu fastai v1 (ColorizeVideo_gen.pth) na DeOldifyVideoNet."""
    return {k.replace(".blur.", ".blur_layer."): v for k, v in sd.items()}


class DeOldifyVideoPipeline:
    """Uruchamia model DeOldify ColorizeVideo_gen.pth w czystym PyTorch."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, weights_path: Path, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DeOldifyVideoNet()

        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        mapped = _remap_fastai_state_dict(sd)
        self.model.load_state_dict(mapped, strict=True)
        self.model = self.model.to(self.device).eval()

    def predict_ab(
        self,
        img_bgr: np.ndarray,
        render_factor: int = 21,
        saturation: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Zwraca (orig_l, pred_ab) w przestrzeni CIE LAB (float32)."""
        h, w = img_bgr.shape[:2]
        render_sz = int(render_factor) * 16

        # Oryginalny kanał jasności L
        img_f = img_bgr.astype(np.float32) / 255.0
        orig_l = cv2.cvtColor(img_f, cv2.COLOR_BGR2Lab)[:, :, :1]

        # DeOldify expects stretched square grayscale RGB
        small_bgr = cv2.resize(img_bgr, (render_sz, render_sz), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        gray_rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32) / 255.0
        norm_rgb = (gray_rgb - self.IMAGENET_MEAN) / self.IMAGENET_STD

        x = torch.from_numpy(norm_rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            y = self.model(x)[0].cpu().float().numpy().transpose(1, 2, 0)

        out_rgb = np.clip(y * self.IMAGENET_STD + self.IMAGENET_MEAN, 0.0, 1.0)
        out_rgb_full = cv2.resize(out_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        out_bgr_full = out_rgb_full[:, :, ::-1].astype(np.float32)
        pred_ab = cv2.cvtColor(out_bgr_full, cv2.COLOR_BGR2Lab)[:, :, 1:]

        if saturation != 1.0:
            pred_ab = pred_ab * float(saturation)
        pred_ab = np.clip(pred_ab, -110.0, 110.0)
        return orig_l, pred_ab
