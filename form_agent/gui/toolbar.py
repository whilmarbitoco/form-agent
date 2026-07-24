"""Floating always-on-top toolbar: window/region capture-target picker +
prompt editing + start/stop control for a FormFillingPipeline run.

Kept as pure Tk wiring — the testable logic (rect math, YAML persistence,
window enumeration) lives in region_select.py / config_persist.py /
perception.capture, not here.
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from dataclasses import replace
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any

from ..pipeline import FormFillingPipeline
from . import region_select
from .config_persist import save_gui_overrides

logger = logging.getLogger(__name__)

_FINISHED = "__FINISHED__"

# Status-dot colors per discrete run state — driven by explicit state
# transitions (Start/Stop/finish), not parsed from free-text log lines.
_STATE_COLORS = {
    "idle": "#9aa0a6",
    "running": "#2b7de9",
    "stopping": "#f39c12",
    "done": "#2ecc71",
    "error": "#e74c3c",
}
_STATE_LABELS = {
    "idle": "Idle",
    "running": "Running",
    "stopping": "Stopping…",
    "done": "Done",
    "error": "Error",
}


class _QueueLogHandler(logging.Handler):
    """Forwards log records to a queue so the Tk main thread can safely poll
    them instead of the worker (pipeline) thread touching widgets directly."""

    def __init__(self, q: "queue.Queue[str]"):
        super().__init__(level=logging.INFO)
        self._queue = q

    def emit(self, record: logging.LogRecord) -> None:
        self._queue.put(self.format(record))


class ToolbarApp:
    def __init__(
        self,
        config: Any,
        persona: dict[str, Any],
        config_path: str | None,
        allow_submit: bool,
        max_steps: int | None,
    ):
        self.config = config
        self.persona = persona
        self.config_path = config_path
        self.allow_submit = allow_submit
        self.max_steps = max_steps

        self._pipeline: FormFillingPipeline | None = None
        self._run_thread: threading.Thread | None = None
        self._log_queue: "queue.Queue[str]" = queue.Queue()
        self._log_handler: logging.Handler | None = None

        self.root = tk.Tk()
        self.root.title("form-agent")
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass  # fall back to the platform default theme

        self._place_top_right()
        self._build_widgets()
        self._set_state("idle")
        self._refresh_target_label()
        self._refresh_window_list()

    def run(self) -> None:
        self.root.mainloop()

    # -- layout ------------------------------------------------------------

    def _place_top_right(self) -> None:
        self.root.update_idletasks()
        width = 340
        screen_w = self.root.winfo_screenwidth()
        self.root.geometry(f"{width}x430+{screen_w - width - 20}+20")

    def _build_widgets(self) -> None:
        root = self.root
        root.configure(padx=0, pady=0)

        # -- status header --
        header = ttk.Frame(root)
        header.pack(fill="x", padx=10, pady=6)
        self._status_dot = tk.Canvas(header, width=14, height=14, highlightthickness=0)
        self._status_dot.pack(side="left", padx=(0, 6))
        self._dot_id = self._status_dot.create_oval(2, 2, 12, 12, fill=_STATE_COLORS["idle"], outline="")
        self.state_var = tk.StringVar(value=_STATE_LABELS["idle"])
        ttk.Label(header, textvariable=self.state_var, font=("Segoe UI", 10, "bold")).pack(side="left")

        self.detail_var = tk.StringVar(value="")
        ttk.Label(root, textvariable=self.detail_var, anchor="w", wraplength=310).pack(
            fill="x", padx=10, pady=(0, 6)
        )

        # -- capture target --
        target_frame = ttk.LabelFrame(root, text="Capture Target")
        target_frame.pack(fill="x", padx=10, pady=6)

        self.target_var = tk.StringVar(value="")
        ttk.Label(target_frame, textvariable=self.target_var, anchor="w", wraplength=300).pack(
            fill="x", padx=8, pady=(6, 4)
        )

        window_row = ttk.Frame(target_frame)
        window_row.pack(fill="x", padx=8, pady=2)
        self.window_combo = ttk.Combobox(window_row, state="readonly")
        self.window_combo.pack(side="left", fill="x", expand=True)
        self.window_combo.bind("<<ComboboxSelected>>", self._on_pick_window)
        ttk.Button(window_row, text="Refresh", command=self._refresh_window_list, width=8).pack(
            side="left", padx=(6, 0)
        )

        region_row = ttk.Frame(target_frame)
        region_row.pack(fill="x", padx=8, pady=(4, 8))
        ttk.Button(region_row, text="Select Region…", command=self._on_select_region).pack(
            side="left", expand=True, fill="x"
        )
        ttk.Button(region_row, text="Save Target", command=self._on_save_target).pack(
            side="left", expand=True, fill="x", padx=(6, 0)
        )

        # -- prompt --
        prompt_frame = ttk.LabelFrame(root, text="Prompt")
        prompt_frame.pack(fill="x", padx=10, pady=6)
        ttk.Button(prompt_frame, text="Edit Prompt…", command=self._on_edit_prompt).pack(
            fill="x", padx=8, pady=8
        )

        # -- run control --
        run_frame = ttk.LabelFrame(root, text="Run")
        run_frame.pack(fill="x", padx=10, pady=6)
        run_row = ttk.Frame(run_frame)
        run_row.pack(fill="x", padx=8, pady=8)
        self.start_btn = ttk.Button(run_row, text="Start", command=self._on_start)
        self.start_btn.pack(side="left", expand=True, fill="x")
        self.stop_btn = ttk.Button(run_row, text="Stop", command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", expand=True, fill="x", padx=(6, 0))

    def _set_state(self, state: str) -> None:
        self._status_dot.itemconfig(self._dot_id, fill=_STATE_COLORS[state])
        self.state_var.set(_STATE_LABELS[state])

    def _refresh_target_label(self) -> None:
        if self.config.capture_window_title:
            self.target_var.set(f"Window: {self.config.capture_window_title}")
        elif self.config.screenshot_region:
            self.target_var.set("Region: %d,%d,%d,%d" % self.config.screenshot_region)
        else:
            self.target_var.set("Target: full screen")

    # -- capture target: window picker + region select ----------------------

    def _refresh_window_list(self) -> None:
        from ..perception.capture import list_visible_windows

        titles = list_visible_windows()
        self.window_combo["values"] = titles
        if self.config.capture_window_title in titles:
            self.window_combo.set(self.config.capture_window_title)
        else:
            self.window_combo.set("")

    def _on_pick_window(self, _event: tk.Event) -> None:
        title = self.window_combo.get()
        if not title:
            return
        self.config = replace(self.config, capture_window_title=title)
        self._refresh_target_label()

    def _on_select_region(self) -> None:
        rect = region_select.select_region(self.root)
        if rect is None:
            return
        # Pixel-region selection is the manual fallback — an explicit choice
        # to stop tracking a window by title, so it takes over as the target.
        self.config = replace(self.config, screenshot_region=rect, capture_window_title=None)
        self.window_combo.set("")
        self._refresh_target_label()

    def _on_save_target(self) -> None:
        if self.config.capture_window_title:
            self._save_to_disk(capture_window_title=self.config.capture_window_title)
        elif self.config.screenshot_region:
            self._save_to_disk(screenshot_region=self.config.screenshot_region)
        else:
            messagebox.showinfo("Nothing to save", "Pick a window or select a region first.")

    # -- prompt editor ---------------------------------------------------------

    def _on_edit_prompt(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("VLM system prompt")
        dialog.geometry("640x480")
        dialog.transient(self.root)
        dialog.grab_set()

        text = scrolledtext.ScrolledText(dialog, wrap="word")
        text.insert("1.0", self.config.vlm_system_prompt)
        text.pack(fill="both", expand=True, padx=8, pady=8)

        btn_row = ttk.Frame(dialog)
        btn_row.pack(fill="x", padx=8, pady=(0, 8))

        def do_save(persist_to_disk: bool) -> None:
            new_prompt = text.get("1.0", "end-1c")
            self.config = replace(self.config, vlm_system_prompt=new_prompt)
            if persist_to_disk:
                self._save_to_disk(vlm_system_prompt=new_prompt)
            dialog.destroy()

        ttk.Button(btn_row, text="Cancel", command=dialog.destroy).pack(side="right")
        ttk.Button(btn_row, text="Save to config.yml", command=lambda: do_save(True)).pack(
            side="right", padx=(0, 8)
        )
        ttk.Button(btn_row, text="Save (this run only)", command=lambda: do_save(False)).pack(
            side="right", padx=(0, 8)
        )

    def _save_to_disk(self, **fields: Any) -> None:
        path = self.config_path
        if not path:
            path = filedialog.asksaveasfilename(
                title="Save config.yml as…",
                defaultextension=".yml",
                filetypes=[("YAML", "*.yml *.yaml")],
                initialfile="config.yml",
            )
            if not path:
                return
            self.config_path = path
        try:
            save_gui_overrides(path, **fields)
        except ImportError as exc:
            messagebox.showerror("Cannot save", str(exc))
        except OSError as exc:
            messagebox.showerror("Cannot save", f"Could not write {path}: {exc}")

    # -- run control -----------------------------------------------------------

    def _on_start(self) -> None:
        if not self.config.capture_window_title:
            # A fixed pixel region has no concept of "the target window", so
            # there's nothing to re-foreground if focus is lost after this
            # click (e.g. to whatever the run's first keyboard-only scroll
            # then goes to instead of the browser). Window-title tracking
            # (picked via the combobox above) is what makes that recoverable.
            proceed = messagebox.askyesno(
                "No window target set",
                "No window target is set — the agent can't recover focus if "
                "it's lost after clicking Start (a fixed region has no "
                "window to re-raise). Pick one from Target Window first for "
                "a reliable run.\n\nContinue anyway with a fixed region?",
            )
            if not proceed:
                return

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self._set_state("running")
        self.detail_var.set("Starting…")

        self._log_handler = _QueueLogHandler(self._log_queue)
        logging.getLogger("form_agent").addHandler(self._log_handler)

        pipe = FormFillingPipeline.from_config(
            self.config,
            persona=self.persona,
            allow_submit=self.allow_submit,
            max_steps=self.max_steps,
        )
        pipe.start_kill_switch()
        self._pipeline = pipe

        def worker() -> None:
            try:
                report = pipe.run()
            except Exception as exc:  # surface to the toolbar instead of dying silently
                logger.exception("pipeline run failed")
                self._log_queue.put(f"__ERROR__:Error: {exc}")
                self._log_queue.put(_FINISHED)
                return
            summary = (
                "Done: %s | steps=%d answered=%d skipped=%d unreachable=%d scrolls=%d submitted=%s"
                % (
                    report.stopped_reason,
                    report.steps,
                    report.answered,
                    report.skipped,
                    report.unreachable,
                    report.scrolls,
                    report.submitted,
                )
            )
            unreachable = [r.label for r in report.field_ledger if r.status == "unreachable"]
            if unreachable:
                summary += "\nUnreachable: " + "; ".join(unreachable)
            self._log_queue.put(summary)
            self._log_queue.put(_FINISHED)

        self._run_thread = threading.Thread(target=worker, daemon=True)
        self._run_thread.start()
        self.root.after(200, self._poll_log_queue)

    def _on_stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.request_stop()
            self._set_state("stopping")

    def _poll_log_queue(self) -> None:
        finished = False
        errored = False
        try:
            while True:
                msg = self._log_queue.get_nowait()
                if msg == _FINISHED:
                    finished = True
                    continue
                if msg.startswith("__ERROR__:"):
                    errored = True
                    msg = msg[len("__ERROR__:") :]
                self.detail_var.set(msg[:300])
        except queue.Empty:
            pass

        if finished:
            self._run_finished(errored)
        elif self._run_thread is not None and self._run_thread.is_alive():
            self.root.after(200, self._poll_log_queue)

    def _run_finished(self, errored: bool) -> None:
        if self._log_handler is not None:
            logging.getLogger("form_agent").removeHandler(self._log_handler)
            self._log_handler = None
        self._pipeline = None
        self._run_thread = None
        self._set_state("error" if errored else "done")
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def _on_close(self) -> None:
        if self._pipeline is not None:
            self._pipeline.request_stop()
        if self._run_thread is not None and self._run_thread.is_alive():
            self._run_thread.join(timeout=5.0)
        self.root.destroy()
