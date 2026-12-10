import cv2
import numpy as np

from homr.odyssey_glyphs import find_hairpins


class _Page:
    """What find_hairpins reads of a PageInk, with nothing recognised by Homr."""

    def __init__(self, gray: np.ndarray) -> None:
        self.shape = gray.shape
        self.darkness = 1 - gray.astype(np.float32) / 255
        self.homr = np.zeros(gray.shape, dtype=bool)
        self.staff = np.zeros(gray.shape, dtype=bool)


def test_hairpin_with_a_dynamic_at_its_point_is_found() -> None:
    page = np.full((300, 900), 255, dtype=np.uint8)
    unit = 20.0
    lines = [20.0 + i * unit for i in range(5)]
    y = 160
    cv2.line(page, (200, y), (650, y - 14), 0, 3, cv2.LINE_AA)
    cv2.line(page, (200, y), (650, y + 14), 0, 3, cv2.LINE_AA)
    cv2.ellipse(page, (180, y), (14, 20), 0, 0, 360, 0, -1)  # the "p", a few pixels from the point

    found = find_hairpins(_Page(page), lines, unit, 40, 860)  # type: ignore[arg-type]

    assert [h["type"] for h in found] == ["crescendo"]
    assert abs(found[0]["x0"] - 200) < unit
    assert abs(found[0]["x1"] - 650) < unit
    assert abs(found[0]["y"] - y) < 0.3 * unit
