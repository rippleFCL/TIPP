from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class Frame:
    """One image moving through the pipeline.

    ``data`` is an H×W×4 ``uint8`` array: red, green, blue and alpha, with
    straight (not premultiplied) alpha, 255 being opaque. An H×W×3 array is
    accepted and made opaque. Emitting a frame hands it over: the sender must
    not modify ``data`` afterwards.
    """

    data: np.ndarray
    timestamp: float = field(default_factory=time.monotonic)
    seq: int = 0
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        d = self.data
        if d.dtype != np.uint8 or d.ndim != 3 or d.shape[2] not in (3, 4):
            got = "x".join(map(str, d.shape)) or "a scalar"
            raise ValueError(f"frame data must be HxWx4 (or HxWx3) uint8, got {got} {d.dtype}")
        if d.shape[2] == 3:
            self.data = with_alpha(d)

    @property
    def rgb(self) -> np.ndarray:
        """H×W×3 colour, ignoring alpha (a view)."""
        return self.data[..., :3]

    @property
    def alpha(self) -> np.ndarray:
        """H×W alpha, 0-255 (a view)."""
        return self.data[..., 3]

    def flatten(self, background: Sequence[int] = (0, 0, 0)) -> np.ndarray:
        """H×W×3 colour composited onto a solid background: what an opaque display shows."""
        a = self.data[..., 3:].astype(np.float32) / 255
        out = self.data[..., :3] * a + np.asarray(background, np.float32) * (1 - a)
        return out.round().astype(np.uint8)

    def copy(self) -> Frame:
        return Frame(self.data.copy(), self.timestamp, self.seq, self.metadata.copy())


def with_alpha(rgb: np.ndarray, alpha: int = 255) -> np.ndarray:
    """H×W×3 -> H×W×4 with a constant alpha."""
    out = np.empty((*rgb.shape[:2], 4), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = alpha
    return out


def over(dst: np.ndarray, src: np.ndarray, opacity: float = 1.0) -> None:
    """Composite ``src`` (H×W×4 uint8, straight alpha) over ``dst`` in place.

    ``dst`` is H×W×4 float32 with colour 0-255 and alpha 0-1: start from
    ``blank()`` and finish with ``to_uint8()``. ``opacity`` (0-1) scales the
    source's alpha.
    """
    a = src[..., 3:].astype(np.float32) * (opacity / 255)
    da = dst[..., 3:]
    keep = da * (1 - a)
    out_a = a + keep
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = (src[..., :3] * a + dst[..., :3] * keep) / out_a
    dst[..., :3] = np.where(out_a > 0, rgb, 0)
    dst[..., 3:] = out_a


def blank(height: int, width: int, color: Sequence[int] = (0, 0, 0, 0)) -> np.ndarray:
    """A float32 compositing buffer for ``over()``, filled with an RGBA colour."""
    buf = np.empty((height, width, 4), np.float32)
    buf[..., :3] = color[:3]
    buf[..., 3] = (color[3] if len(color) > 3 else 255) / 255
    return buf


def to_uint8(buf: np.ndarray) -> np.ndarray:
    """A compositing buffer back to H×W×4 uint8."""
    out = np.empty(buf.shape, np.uint8)
    out[..., :3] = np.clip(buf[..., :3].round(), 0, 255)
    out[..., 3] = np.clip((buf[..., 3] * 255).round(), 0, 255)
    return out


def crossfade(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Blend two H×W×4 uint8 frames: ``t`` 0 is ``a``, 1 is ``b``. Alpha-aware: colours
    are mixed weighted by alpha, so fading from a see-through pixel keeps ``b``'s colour."""
    if t <= 0:
        return a.copy()
    if t >= 1:
        return b.copy()
    aa = a[..., 3:].astype(np.float32) / 255
    ba = b[..., 3:].astype(np.float32) / 255
    alpha = aa * (1 - t) + ba * t
    premult = a[..., :3] * aa * (1 - t) + b[..., :3] * ba * t
    out = np.empty(a.shape, np.uint8)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[..., :3] = np.clip(np.where(alpha > 0, premult / alpha, 0).round(), 0, 255)
    out[..., 3] = np.clip((alpha[..., 0] * 255).round(), 0, 255)
    return out
