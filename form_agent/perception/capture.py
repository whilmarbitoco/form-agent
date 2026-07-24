"""Screen capture — either a fixed screen region/monitor, or a live window.

Window-handle capture (window_title set) tracks the actual target window's
current bounds on every grab(), rather than trusting a static screen region
to always contain it. This is what fixes window-overlap contamination at the
source: a terminal or file-explorer window sitting on top of a *static*
region gets captured right along with it, but a window looked up by handle
and brought to the foreground each time cannot be shadowed that way. Requires
pywin32 (Windows-only, optional extra) — falls back to region/monitor capture
when window_title is unset, so this stays opt-in and cross-platform-safe by
default.
"""

import logging

import mss
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class WindowNotFoundError(RuntimeError):
    """No visible window matched the configured title substring."""


class ScreenCapture:
    def __init__(
        self,
        monitor: int = 1,
        region=None,
        window_title: str | None = None,
        window_crop_top: int = 0,
    ):
        self.monitor = monitor
        self.region = region
        self.window_title = window_title
        # GetWindowRect returns the *whole* window (title bar, tabs, URL bar,
        # bookmarks bar) — that's app-rendered content, not OS window
        # decoration, so no rect API can exclude it. window_crop_top trims a
        # fixed pixel margin off the top, mirroring how a manually-tuned
        # screenshot_region already skips browser chrome today.
        self.window_crop_top = window_crop_top
        self.sct = mss.mss()
        self._last_area: dict | None = None

    def grab(self) -> Image.Image:
        area = self._resolve_area()
        self._last_area = area
        shot = self.sct.grab(area)
        img = Image.frombytes("RGB", shot.size, shot.rgb)
        return img

    def last_offset(self) -> tuple[int, int]:
        """Absolute screen (left, top) of the most recent grab() — dynamic
        for window-title capture (the window can move between grabs), static
        for region/monitor capture. (0, 0) if grab() hasn't run yet."""
        if self._last_area is None:
            return 0, 0
        return int(self._last_area["left"]), int(self._last_area["top"])

    def last_bottom(self) -> int | None:
        """Absolute screen y of the bottom edge of the most recent grab(),
        or None if grab() hasn't run yet."""
        if self._last_area is None:
            return None
        return int(self._last_area["top"]) + int(self._last_area["height"])

    def _resolve_area(self):
        if self.window_title:
            area = _window_rect_as_area(self.window_title)
            crop = max(0, min(self.window_crop_top, area["height"]))
            area["top"] += crop
            area["height"] -= crop
            return area
        if self.region:
            left, top, width, height = self.region
            return {"left": left, "top": top, "width": width, "height": height}
        return self.sct.monitors[self.monitor]

    def to_np(self) -> np.ndarray:
        return np.array(self.grab())


def ensure_foreground(title_substring: str) -> int:
    """Find the visible window whose title contains title_substring
    (case-insensitive) and bring it to the foreground. Returns its hwnd.

    Shared by capture (before every screenshot) and actuation (before every
    click/type/scroll) — re-asserting focus right before *acting*, not just
    before reading, is what closes the gap that let a run drift onto another
    window mid-action: a window found and foregrounded for a screenshot can
    still lose focus again (another app raised, alt-tab) before the click or
    keystroke that follows actually fires.

    Raises WindowNotFoundError if no window matches — a hard failure, since
    without a located window there's nowhere safe to act. A failure of
    SetForegroundWindow itself (Windows' foreground-lock can block a
    background process from stealing focus) is only logged, not raised, so a
    window we found but couldn't fully raise is still used rather than
    aborting entirely.
    """
    try:
        import win32con
        import win32gui
    except ImportError as exc:
        raise ImportError(
            "Window-based capture (capture_window_title) requires pywin32. "
            "Install it with: pip install form-agent[windows]"
        ) from exc

    hwnd = _find_window(title_substring)
    if hwnd is None:
        raise WindowNotFoundError(
            f"No visible window found with title containing {title_substring!r}"
        )

    try:
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        _force_foreground(hwnd)
    except Exception:
        logger.warning(
            "Could not bring window %r to the foreground",
            title_substring,
            exc_info=True,
        )

    return hwnd


def _force_foreground(hwnd: int) -> None:
    """SetForegroundWindow alone is silently blocked by Windows' foreground-
    lock whenever the calling process wasn't the one the user last interacted
    with (exactly the case right after clicking "Start" in the Tk toolbar —
    the browser was never actually raised, and keyboard-only actions like
    scroll() then went nowhere, with no exception or warning to show for it).
    The standard workaround: temporarily attach this thread's input state to
    the thread that currently owns the foreground window (and to the target
    window's own thread), which lets SetForegroundWindow actually take
    effect, then detach again immediately after.
    """
    import win32api
    import win32gui
    import win32process

    current_thread = win32api.GetCurrentThreadId()
    fg_hwnd = win32gui.GetForegroundWindow()
    target_thread, _ = win32process.GetWindowThreadProcessId(hwnd)
    fg_thread, _ = win32process.GetWindowThreadProcessId(fg_hwnd) if fg_hwnd else (0, 0)

    attached = []
    for other_thread in {target_thread, fg_thread} - {current_thread, 0}:
        win32process.AttachThreadInput(current_thread, other_thread, True)
        attached.append(other_thread)
    try:
        win32gui.BringWindowToTop(hwnd)
        win32gui.SetForegroundWindow(hwnd)
    finally:
        for other_thread in attached:
            win32process.AttachThreadInput(current_thread, other_thread, False)


def _window_rect_as_area(title_substring: str) -> dict:
    """Find+foreground the target window (see ensure_foreground) and return
    its current screen rect in mss's {left, top, width, height} format.
    Re-resolved on every call since the window can move/resize between grabs.
    """
    hwnd = ensure_foreground(title_substring)
    import win32gui  # guaranteed importable here — ensure_foreground already raised otherwise

    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    return {"left": left, "top": top, "width": right - left, "height": bottom - top}


def _find_window(title_substring: str) -> int | None:
    import win32gui

    needle = title_substring.lower()
    matches: list[int] = []

    def _enum_handler(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and needle in win32gui.GetWindowText(hwnd).lower():
            matches.append(hwnd)

    win32gui.EnumWindows(_enum_handler, None)
    return matches[0] if matches else None


def list_visible_windows() -> list[str]:
    """Titles of all visible top-level windows with a non-empty title, for a
    window-target picker UI. Empty list (not an error) if pywin32 isn't
    installed, so callers can degrade gracefully."""
    try:
        import win32gui
    except ImportError:
        return []

    titles: list[str] = []

    def _enum_handler(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd)
            if title.strip():
                titles.append(title)

    win32gui.EnumWindows(_enum_handler, None)
    return titles
