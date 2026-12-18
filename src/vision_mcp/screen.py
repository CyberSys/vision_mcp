"""Screen capture helpers (Windows multi-monitor aware; primary screen elsewhere)."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageGrab


@dataclass
class Monitor:
    index: int
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def as_dict(self) -> dict:
        return {"index": self.index, "left": self.left, "top": self.top, "right": self.right,
                "bottom": self.bottom, "width": self.width, "height": self.height}


def list_monitors() -> list[Monitor]:
    if sys.platform != "win32":
        return []
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:  # noqa: BLE001
        return []
    found: list[Monitor] = []
    try:
        user32 = ctypes.windll.user32
        proc_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.POINTER(wintypes.RECT), ctypes.c_double)

        def _cb(hmon, hdc, lprect, lparam):  # noqa: ANN001
            r = lprect.contents
            found.append(Monitor(len(found), int(r.left), int(r.top), int(r.right), int(r.bottom)))
            return 1

        user32.EnumDisplayMonitors(0, 0, proc_type(_cb), 0)
    except Exception:  # noqa: BLE001
        return []
    return found


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def capture_screen(save_path: str | None = None, all_screens: bool = False, monitor: int = -1,
                   region: list[int] | None = None) -> dict:
    """Capture the primary screen, all screens, one monitor (0-based index) or a region in virtual-screen pixels."""
    mons = list_monitors()
    if region is not None and len(region) != 4:
        raise ValueError("region must be [left, top, right, bottom] in screen pixels")
    if sys.platform == "win32" and mons:
        shot = ImageGrab.grab(all_screens=True)
        origin_l = min(m.left for m in mons)
        origin_t = min(m.top for m in mons)
        if monitor >= 0:
            if monitor >= len(mons):
                raise ValueError(f"monitor index {monitor} out of range (found {len(mons)})")
            m = mons[monitor]
            box = (m.left - origin_l, m.top - origin_t, m.right - origin_l, m.bottom - origin_t)
        elif region is not None:
            l, t, r, b = [int(v) for v in region]
            box = (l - origin_l, t - origin_t, r - origin_l, b - origin_t)
        elif all_screens:
            box = None
        else:
            m = mons[0]
            box = (m.left - origin_l, m.top - origin_t, m.right - origin_l, m.bottom - origin_t)
        if box is not None:
            shot = shot.crop(box)
    else:
        if monitor > 0:
            raise ValueError("multiple monitors are only supported on Windows")
        shot = ImageGrab.grab()
        if region is not None:
            shot = shot.crop(tuple(int(v) for v in region))

    if save_path:
        p = Path(os.path.expandvars(os.path.expanduser(save_path)))
        if not p.is_absolute():
            p = Path.cwd() / p
    else:
        p = Path(tempfile.gettempdir()) / "vision_mcp" / f"screen_{_timestamp()}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    shot.save(p, format="PNG")
    return {"path": str(p.resolve()), "width": shot.size[0], "height": shot.size[1],
            "monitors": [m.as_dict() for m in mons]}
