from __future__ import annotations

import numpy as np
import pytest

from tipp import Frame
from tipp.config import to_rgba
from tipp.frame import blank, over, to_uint8


def px(*rgba: int) -> np.ndarray:
    return np.array([[rgba]], np.uint8)


def test_rgb_is_made_opaque() -> None:
    f = Frame(np.full((2, 3, 3), 9, np.uint8))
    assert f.data.shape == (2, 3, 4) and (f.alpha == 255).all() and (f.rgb == 9).all()


def test_rgba_is_kept_as_is() -> None:
    data = np.zeros((1, 2, 4), np.uint8)
    assert Frame(data).data is data


@pytest.mark.parametrize(
    ("data", "got"),
    [(np.zeros((2, 2, 2), np.uint8), "2x2x2 uint8"), (np.zeros((2, 2), np.uint8), "2x2 uint8"),
     (np.zeros((1, 1, 4)), "1x1x4 float64")],
)
def test_bad_frames_are_refused(data: np.ndarray, got: str) -> None:
    with pytest.raises(ValueError, match=f"frame data must be HxWx4 \\(or HxWx3\\) uint8, got {got}"):
        Frame(data)


def test_flatten() -> None:
    f = Frame(np.array([[[200, 100, 50, 255], [200, 100, 50, 0], [200, 100, 50, 128]]], np.uint8))
    assert f.flatten().tolist() == [[[200, 100, 50], [0, 0, 0], [100, 50, 25]]]
    assert f.flatten((10, 10, 10)).tolist()[0][1] == [10, 10, 10]


def test_to_rgba() -> None:
    assert to_rgba((1, 2, 3)) == (1, 2, 3, 255) and to_rgba((1, 2, 3, 4)) == (1, 2, 3, 4)


def composite(*layers: tuple[np.ndarray, float], background: tuple[int, ...] = (0, 0, 0, 0)) -> list[int]:
    buf = blank(1, 1, background)
    for data, opacity in layers:
        over(buf, data, opacity)
    return to_uint8(buf)[0, 0].tolist()


def test_over() -> None:
    red, blue = px(255, 0, 0, 255), px(0, 0, 255, 255)
    assert composite((red, 1)) == [255, 0, 0, 255]  # onto nothing
    assert composite((red, 1), (blue, 1)) == [0, 0, 255, 255]  # opaque covers
    assert composite((red, 1), (blue, 0.5)) == [128, 0, 128, 255]  # opacity mixes
    assert composite((red, 1), (px(0, 0, 255, 128), 1)) == [127, 0, 128, 255]  # so does alpha
    assert composite((red, 1), (px(0, 0, 255, 0), 1)) == [255, 0, 0, 255]  # alpha 0 is invisible
    assert composite((px(0, 0, 255, 128), 1)) == [0, 0, 255, 128]  # straight alpha: colour kept
    assert composite((px(0, 0, 255, 128), 0)) == [0, 0, 0, 0]
    assert composite((px(0, 0, 255, 128), 1), background=(255, 0, 0)) == [127, 0, 128, 255]


def test_crossfade() -> None:
    from tipp.frame import crossfade

    red, blue, clear = px(255, 0, 0, 255), px(0, 0, 255, 255), px(0, 0, 0, 0)
    assert crossfade(red, blue, 0).tolist() == red.tolist() and crossfade(red, blue, 1).tolist() == blue.tolist()
    assert crossfade(red, blue, 0.5)[0, 0].tolist() == [128, 0, 128, 255]
    assert crossfade(clear, blue, 0.5)[0, 0].tolist() == [0, 0, 255, 128]  # no darkening from see-through
    assert crossfade(clear, clear, 0.5)[0, 0].tolist() == [0, 0, 0, 0]
