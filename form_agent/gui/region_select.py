"""Full-screen drag-to-select capture-region overlay (Snipping-Tool-style).

Tk window "-alpha" dims a whole window uniformly — there's no way to punch an
undimmed hole in it for the selection box. So instead this freezes a
screenshot, darkens a copy of it for the background, and paints the true
(undimmed) screenshot pixels back in only inside the drag rectangle — the
same "spotlight" trick real snipping tools use.

normalize_rect() is pure and unit-tested without a display; select_region()
is the only piece that touches a live Tk display, exercised manually.
"""

from __future__ import annotations

import tkinter as tk

MIN_SIZE = 2  # a drag smaller than this in either axis isn't a usable region
DIM_FACTOR = 0.4  # brightness multiplier for the dimmed background (0=black, 1=unchanged)


def normalize_rect(x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
    """Turn two drag corners (any direction) into (left, top, width, height)."""
    left, right = sorted((int(x0), int(x1)))
    top, bottom = sorted((int(y0), int(y1)))
    return left, top, right - left, bottom - top


def select_region(root: tk.Misc) -> tuple[int, int, int, int] | None:
    """Dim a frozen screenshot of the whole (multi-monitor) screen and let
    the user drag a rectangle; the screen's real, undimmed pixels show
    through inside the drag box as it's dragged. Returns (left, top, width,
    height) in absolute screen coordinates, or None if cancelled (Escape, or
    too small a drag)."""
    import mss
    from PIL import Image, ImageEnhance, ImageTk

    with mss.mss() as sct:
        virt = sct.monitors[0]  # bounding box of every monitor combined
        raw = sct.grab(virt)
    original = Image.frombytes("RGB", raw.size, raw.rgb)
    dimmed = ImageEnhance.Brightness(original).enhance(DIM_FACTOR)

    overlay = tk.Toplevel(root)
    overlay.geometry(f"{virt['width']}x{virt['height']}+{virt['left']}+{virt['top']}")
    overlay.overrideredirect(True)
    overlay.attributes("-topmost", True)

    canvas = tk.Canvas(
        overlay, cursor="cross", highlightthickness=0, width=virt["width"], height=virt["height"]
    )
    canvas.pack(fill="both", expand=True)

    # Keep references — Tk drops PhotoImages with no live Python reference.
    dimmed_photo = ImageTk.PhotoImage(dimmed)
    images: dict[str, ImageTk.PhotoImage | None] = {"dimmed": dimmed_photo, "clear": None}
    canvas.create_image(0, 0, anchor="nw", image=dimmed_photo)

    result: dict[str, tuple[int, int, int, int] | None] = {"rect": None}
    start = {"x": 0, "y": 0}
    clear_id: dict[str, int | None] = {"id": None}
    rect_id: dict[str, int | None] = {"id": None}

    def update_selection(x0: int, y0: int, x1: int, y1: int) -> None:
        left, top, width, height = normalize_rect(x0, y0, x1, y1)
        if width <= 0 or height <= 0:
            return
        crop = original.crop((left, top, left + width, top + height))
        photo = ImageTk.PhotoImage(crop)
        images["clear"] = photo
        if clear_id["id"] is not None:
            canvas.delete(clear_id["id"])
        clear_id["id"] = canvas.create_image(left, top, anchor="nw", image=photo)
        if rect_id["id"] is not None:
            canvas.delete(rect_id["id"])
        rect_id["id"] = canvas.create_rectangle(
            left, top, left + width, top + height, outline="red", width=2
        )

    def on_press(event: tk.Event) -> None:
        start["x"], start["y"] = event.x, event.y
        update_selection(event.x, event.y, event.x, event.y)

    def on_drag(event: tk.Event) -> None:
        update_selection(start["x"], start["y"], event.x, event.y)

    def on_release(event: tk.Event) -> None:
        left, top, width, height = normalize_rect(start["x"], start["y"], event.x, event.y)
        if width >= MIN_SIZE and height >= MIN_SIZE:
            result["rect"] = (left + virt["left"], top + virt["top"], width, height)
        overlay.destroy()

    def on_cancel(_event: tk.Event | None = None) -> None:
        result["rect"] = None
        overlay.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    overlay.bind("<Escape>", on_cancel)

    overlay.focus_force()
    overlay.grab_set()
    overlay.wait_window()
    return result["rect"]
