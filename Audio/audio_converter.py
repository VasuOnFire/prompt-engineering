#!/usr/bin/env python3
"""Media Studio: YouTube/Instagram downloader + separate video/audio editor.

Use only for media you own or have permission to download. This program does not
bypass DRM, private-account access controls, or platform restrictions.

Requirements: Python 3.10+, yt-dlp, FFmpeg/ffprobe. Ollama is optional.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_NAME = "Media Studio — Ollama"
VIDEO_FORMATS = ("mp4", "mkv", "mov", "webm")
AUDIO_FORMATS = ("mp3", "m4a", "wav", "opus")
QUALITIES = ("Best available", "1080p max", "720p max", "480p max", "360p max")
RESIZE_OPTIONS = ("Keep original", "1080p height", "720p height", "480p height", "360p height")
CROP_OPTIONS = ("None", "16:9", "9:16 (vertical)", "1:1 (square)")
ROTATE_OPTIONS = ("0°", "90° clockwise", "180°", "90° counterclockwise")
BITRATES = ("128k", "160k", "192k", "256k", "320k")
SAMPLE_RATES = ("Keep", "22050", "32000", "44100", "48000", "96000")
CHANNEL_OPTIONS = ("Keep", "Mono", "Stereo")
CRF_OPTIONS = ("High quality (18)", "Balanced (23)", "Smaller file (28)")


def parse_time(value: str) -> float | None:
    """Accept blank, seconds, MM:SS, or HH:MM:SS."""
    value = value.strip()
    if not value:
        return None
    try:
        if ":" not in value:
            seconds = float(value)
        else:
            parts = value.split(":")
            if len(parts) not in (2, 3):
                raise ValueError
            nums = [float(p) for p in parts]
            if any(n < 0 for n in nums):
                raise ValueError
            if len(nums) == 2:
                seconds = nums[0] * 60 + nums[1]
            else:
                seconds = nums[0] * 3600 + nums[1] * 60 + nums[2]
        if seconds < 0:
            raise ValueError
        return seconds
    except (ValueError, TypeError):
        raise ValueError(f"Invalid time '{value}'. Use seconds, MM:SS, or HH:MM:SS.")


def format_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def safe_filename(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip().strip(".")
    name = re.sub(r"\s+", " ", name)
    return (name[:150] or "processed_media")


def unique_path(folder: Path, stem: str, extension: str) -> Path:
    extension = extension.lstrip(".")
    candidate = folder / f"{safe_filename(stem)}.{extension}"
    number = 2
    while candidate.exists():
        candidate = folder / f"{safe_filename(stem)} ({number}).{extension}"
        number += 1
    return candidate


def atempo_filters(speed: float) -> list[str]:
    """FFmpeg atempo supports 0.5–2 per filter; chain for wider speeds."""
    if abs(speed - 1.0) < 0.0001:
        return []
    result: list[str] = []
    factor = speed
    while factor < 0.5:
        result.append("atempo=0.5")
        factor /= 0.5
    while factor > 2.0:
        result.append("atempo=2.0")
        factor /= 2.0
    if abs(factor - 1.0) >= 0.0001:
        result.append(f"atempo={factor:.5f}")
    return result


def probe_media(path: Path) -> tuple[float | None, set[str]]:
    """Return (duration seconds, available stream types)."""
    if not shutil.which("ffprobe"):
        return None, set()
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-show_entries", "stream=codec_type", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        data = json.loads(result.stdout or "{}")
        raw_duration = (data.get("format") or {}).get("duration")
        duration = float(raw_duration) if raw_duration not in (None, "N/A") else None
        streams = {s.get("codec_type", "") for s in data.get("streams", [])}
        return duration, streams
    except (subprocess.SubprocessError, ValueError, json.JSONDecodeError, OSError):
        return None, set()


class MediaStudio:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_NAME)
        self.root.geometry("990x820")
        self.root.minsize(850, 700)
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.busy = False
        self.worker: threading.Thread | None = None
        self.vars: dict[str, tk.Variable] = {}
        self._create_vars()
        self._build_ui()
        self.root.after(150, self._poll_events)
        self._check_dependencies()

    def _create_vars(self) -> None:
        defaults: dict[str, tuple[str, object]] = {
            "url": ("str", ""),
            "local_file": ("str", ""),
            "output_dir": ("str", str(Path.home() / "Downloads" / "MediaStudioOutput")),
            "mode": ("str", "Video"),
            "quality": ("str", "Best available"),
            "video_format": ("str", "mp4"),
            "audio_format": ("str", "mp3"),
            "bitrate": ("str", "192k"),
            "output_name": ("str", ""),
            "export_audio": ("bool", False),
            "crf": ("str", "Balanced (23)"),
            "model": ("str", "llama3.2:3b"),
            "ai_prompt": ("str", "Make a 30-second vertical 9:16 video at 720p, 1.25x speed, and 120% volume."),
        }
        for prefix in ("v", "a"):
            defaults.update({
                f"{prefix}_start": ("str", ""),
                f"{prefix}_end": ("str", ""),
                f"{prefix}_speed": ("str", "1.0"),
                f"{prefix}_volume": ("str", "100"),
                f"{prefix}_fade_in": ("str", "0"),
                f"{prefix}_fade_out": ("str", "0"),
                f"{prefix}_normalize": ("bool", False),
                f"{prefix}_denoise": ("bool", False),
            })
        defaults.update({
            "v_resize": ("str", "Keep original"),
            "v_crop": ("str", "None"),
            "v_rotate": ("str", "0°"),
            "v_brightness": ("str", "0"),
            "v_contrast": ("str", "1.0"),
            "v_saturation": ("str", "1.0"),
            "a_sample_rate": ("str", "Keep"),
            "a_channels": ("str", "Keep"),
            "a_title": ("str", ""),
            "a_artist": ("str", ""),
        })
        for name, (kind, default) in defaults.items():
            self.vars[name] = tk.BooleanVar(value=bool(default)) if kind == "bool" else tk.StringVar(value=str(default))

    def _var(self, name: str) -> tk.Variable:
        return self.vars[name]

    def _entry(self, parent: ttk.Frame, label: str, key: str, row: int, col: int = 0,
               width: int = 16, hint: str | None = None) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=6, pady=4)
        entry = ttk.Entry(parent, textvariable=self._var(key), width=width)
        entry.grid(row=row, column=col + 1, sticky="ew", padx=6, pady=4)
        if hint:
            ttk.Label(parent, text=hint, foreground="#666666").grid(row=row, column=col + 2, sticky="w", padx=6, pady=4)
        return entry

    def _combo(self, parent: ttk.Frame, label: str, key: str, options: tuple[str, ...] | list[str],
               row: int, col: int = 0, width: int = 18) -> ttk.Combobox:
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=6, pady=4)
        combo = ttk.Combobox(parent, textvariable=self._var(key), values=options, state="readonly", width=width)
        combo.grid(row=row, column=col + 1, sticky="ew", padx=6, pady=4)
        return combo

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Media Studio", font=("TkDefaultFont", 18, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="Download permitted YouTube/Instagram media or edit a local file. No private/DRM restriction bypass.",
            wraplength=930,
        ).pack(anchor="w", pady=(2, 8))

        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill="both", expand=True)
        source_tab = ttk.Frame(self.notebook, padding=12)
        video_tab = ttk.Frame(self.notebook, padding=12)
        audio_tab = ttk.Frame(self.notebook, padding=12)
        ollama_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(source_tab, text="Source & Output")
        self.notebook.add(video_tab, text="Video Editing")
        self.notebook.add(audio_tab, text="Audio Editing")
        self.notebook.add(ollama_tab, text="Ollama Assistant")
        for tab in (source_tab, video_tab, audio_tab, ollama_tab):
            for c in range(4):
                tab.columnconfigure(c, weight=1 if c in (1, 3) else 0)

        # Source tab
        ttk.Label(source_tab, text="YouTube / Instagram URL").grid(row=0, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(source_tab, textvariable=self._var("url")).grid(row=0, column=1, columnspan=3, sticky="ew", padx=6, pady=5)
        ttk.Label(source_tab, text="Local media file (for editing without downloading)").grid(row=1, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(source_tab, textvariable=self._var("local_file")).grid(row=1, column=1, columnspan=2, sticky="ew", padx=6, pady=5)
        ttk.Button(source_tab, text="Browse…", command=self._browse_file).grid(row=1, column=3, sticky="ew", padx=6, pady=5)
        ttk.Label(source_tab, text="Output folder").grid(row=2, column=0, sticky="w", padx=6, pady=5)
        ttk.Entry(source_tab, textvariable=self._var("output_dir")).grid(row=2, column=1, columnspan=2, sticky="ew", padx=6, pady=5)
        ttk.Button(source_tab, text="Choose folder…", command=self._browse_folder).grid(row=2, column=3, sticky="ew", padx=6, pady=5)
        self._combo(source_tab, "Output type", "mode", ["Video", "Audio"], 3, 0)
        self._combo(source_tab, "Download quality", "quality", QUALITIES, 3, 2)
        self._combo(source_tab, "Video format", "video_format", VIDEO_FORMATS, 4, 0)
        self._combo(source_tab, "Audio format", "audio_format", AUDIO_FORMATS, 4, 2)
        self._combo(source_tab, "Audio bitrate", "bitrate", BITRATES, 5, 0)
        self._combo(source_tab, "Video quality", "crf", CRF_OPTIONS, 5, 2)
        self._entry(source_tab, "Output name (optional)", "output_name", 6, 0, width=22, hint="Blank = source title")
        ttk.Checkbutton(source_tab, text="When exporting a video, also save a separate audio file", variable=self._var("export_audio")).grid(row=7, column=0, columnspan=4, sticky="w", padx=6, pady=8)
        ttk.Separator(source_tab).grid(row=8, column=0, columnspan=4, sticky="ew", padx=6, pady=8)
        ttk.Label(source_tab, text="How to use: choose Video or Audio, paste a supported public/authorized URL, then click Download & Process. For a file already on your computer, select it and click Process Local File.", wraplength=900).grid(row=9, column=0, columnspan=4, sticky="w", padx=6, pady=4)

        # Video editing tab
        ttk.Label(video_tab, text="Video edits (applied when Output type = Video)", font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, columnspan=4, sticky="w", padx=6, pady=(0, 8))
        self._entry(video_tab, "Start", "v_start", 1, 0, hint="e.g. 00:00:10 or 10 seconds")
        self._entry(video_tab, "End", "v_end", 1, 2, hint="blank = end of media")
        self._entry(video_tab, "Playback speed", "v_speed", 2, 0, hint="0.25 to 4.0")
        self._entry(video_tab, "Audio volume (%)", "v_volume", 2, 2, hint="0 to 300")
        self._entry(video_tab, "Fade in (seconds)", "v_fade_in", 3, 0)
        self._entry(video_tab, "Fade out (seconds)", "v_fade_out", 3, 2)
        self._combo(video_tab, "Resize", "v_resize", RESIZE_OPTIONS, 4, 0)
        self._combo(video_tab, "Crop aspect", "v_crop", CROP_OPTIONS, 4, 2)
        self._combo(video_tab, "Rotate", "v_rotate", ROTATE_OPTIONS, 5, 0)
        self._entry(video_tab, "Brightness", "v_brightness", 5, 2, hint="-1 to 1; default 0")
        self._entry(video_tab, "Contrast", "v_contrast", 6, 0, hint="0 to 2; default 1")
        self._entry(video_tab, "Saturation", "v_saturation", 6, 2, hint="0 to 3; default 1")
        ttk.Checkbutton(video_tab, text="Normalize audio loudness", variable=self._var("v_normalize")).grid(row=7, column=0, columnspan=2, sticky="w", padx=6, pady=6)
        ttk.Checkbutton(video_tab, text="Reduce background noise (audio track)", variable=self._var("v_denoise")).grid(row=7, column=2, columnspan=2, sticky="w", padx=6, pady=6)
        ttk.Label(video_tab, text="The editor re-encodes video to apply effects. Crop and resize can change framing; use a copy if you need to preserve the original.", wraplength=900).grid(row=8, column=0, columnspan=4, sticky="w", padx=6, pady=(10, 4))

        # Audio editing tab
        ttk.Label(audio_tab, text="Audio edits (applied when Output type = Audio, or to the separate audio export)", font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, columnspan=4, sticky="w", padx=6, pady=(0, 8))
        self._entry(audio_tab, "Start", "a_start", 1, 0, hint="e.g. 00:00:10 or 10 seconds")
        self._entry(audio_tab, "End", "a_end", 1, 2, hint="blank = end of media")
        self._entry(audio_tab, "Playback speed / tempo", "a_speed", 2, 0, hint="0.25 to 4.0")
        self._entry(audio_tab, "Volume (%)", "a_volume", 2, 2, hint="0 to 300")
        self._entry(audio_tab, "Fade in (seconds)", "a_fade_in", 3, 0)
        self._entry(audio_tab, "Fade out (seconds)", "a_fade_out", 3, 2)
        self._combo(audio_tab, "Sample rate", "a_sample_rate", SAMPLE_RATES, 4, 0)
        self._combo(audio_tab, "Channels", "a_channels", CHANNEL_OPTIONS, 4, 2)
        ttk.Checkbutton(audio_tab, text="Normalize loudness", variable=self._var("a_normalize")).grid(row=5, column=0, columnspan=2, sticky="w", padx=6, pady=6)
        ttk.Checkbutton(audio_tab, text="Reduce background noise", variable=self._var("a_denoise")).grid(row=5, column=2, columnspan=2, sticky="w", padx=6, pady=6)
        self._entry(audio_tab, "Audio title metadata", "a_title", 6, 0, width=22)
        self._entry(audio_tab, "Artist metadata", "a_artist", 6, 2, width=22)
        ttk.Label(audio_tab, text="Audio format and bitrate are selected on the Source & Output tab. Speed changes duration and pitch; use 1.0 to keep the original speed.", wraplength=900).grid(row=7, column=0, columnspan=4, sticky="w", padx=6, pady=(10, 4))

        # Ollama tab
        ttk.Label(ollama_tab, text="Use local Ollama to turn plain English into edit settings.", font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, columnspan=4, sticky="w", padx=6, pady=(0, 8))
        self._entry(ollama_tab, "Ollama model", "model", 1, 0, width=22, hint="e.g. llama3.2:3b")
        ttk.Label(ollama_tab, text="Edit request").grid(row=2, column=0, sticky="nw", padx=6, pady=4)
        self.ai_text = tk.Text(ollama_tab, height=8, wrap="word")
        self.ai_text.grid(row=2, column=1, columnspan=3, sticky="nsew", padx=6, pady=4)
        self.ai_text.insert("1.0", str(self._var("ai_prompt").get()))
        ollama_tab.rowconfigure(2, weight=1)
        ttk.Button(ollama_tab, text="Ask Ollama to fill settings", command=self._ask_ollama).grid(row=3, column=1, sticky="w", padx=6, pady=8)
        ttk.Label(ollama_tab, text="Ollama must be installed and running locally. This helper only fills supported form fields; inspect the settings before processing.", wraplength=900).grid(row=4, column=0, columnspan=4, sticky="w", padx=6, pady=6)

        # Persistent action bar and logs
        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(10, 6))
        self.download_button = ttk.Button(actions, text="Download URL & Process", command=self._start_download)
        self.download_button.pack(side="left", padx=(0, 6))
        self.local_button = ttk.Button(actions, text="Process Local File", command=self._start_local)
        self.local_button.pack(side="left", padx=6)
        self.open_button = ttk.Button(actions, text="Open Output Folder", command=self._open_output_folder)
        self.open_button.pack(side="left", padx=6)
        ttk.Label(actions, textvariable=self._status_var()).pack(side="right", padx=6)
        ttk.Label(outer, text="Activity log", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        log_frame = ttk.Frame(outer)
        log_frame.pack(fill="both", expand=False)
        self.log_box = tk.Text(log_frame, height=8, wrap="word", state="disabled")
        scroll = ttk.Scrollbar(log_frame, command=self.log_box.yview)
        self.log_box.configure(yscrollcommand=scroll.set)
        self.log_box.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _status_var(self) -> tk.StringVar:
        self.status = getattr(self, "status", tk.StringVar(value="Ready"))
        return self.status

    def _check_dependencies(self) -> None:
        missing = []
        if not shutil.which("ffmpeg"):
            missing.append("FFmpeg")
        if not shutil.which("ffprobe"):
            missing.append("ffprobe (usually included with FFmpeg)")
        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            missing.append("Python package yt-dlp")
        if missing:
            self._log("Missing requirement(s): " + ", ".join(missing))
            self._log("See README_media_studio.txt for installation steps.")
        else:
            self._log("Dependencies detected: yt-dlp, FFmpeg, ffprobe.")
        self._log("Ollama is optional; install/start it and pull a model to use the assistant tab.")

    def _browse_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a media file",
            filetypes=[("Media files", "*.mp4 *.mkv *.mov *.webm *.mp3 *.m4a *.wav *.opus *.aac *.flac *.ogg"), ("All files", "*.*")],
        )
        if path:
            self._var("local_file").set(path)

    def _browse_folder(self) -> None:
        path = filedialog.askdirectory(title="Choose output folder", mustexist=True)
        if path:
            self._var("output_dir").set(path)

    def _open_output_folder(self) -> None:
        path = Path(str(self._var("output_dir").get()).strip()).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(path)  # type: ignore[attr-defined]
            elif __import__("sys").platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Cannot open folder", str(exc))

    def _log(self, message: str) -> None:
        self.events.put(("log", message))

    def _set_status(self, message: str) -> None:
        self.events.put(("status", message))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self.log_box.configure(state="normal")
                    self.log_box.insert("end", str(payload) + "\n")
                    self.log_box.see("end")
                    self.log_box.configure(state="disabled")
                elif kind == "status":
                    self._status_var().set(str(payload))
                elif kind == "busy":
                    self.busy = bool(payload)
                    state = "disabled" if self.busy else "normal"
                    self.download_button.configure(state=state)
                    self.local_button.configure(state=state)
                elif kind == "error":
                    messagebox.showerror("Media Studio", str(payload))
                elif kind == "done":
                    messagebox.showinfo("Media Studio", str(payload))
                elif kind == "ai_settings":
                    self._apply_ai_settings(payload)  # type: ignore[arg-type]
                elif kind == "ai_error":
                    messagebox.showerror("Ollama Assistant", str(payload))
        except queue.Empty:
            pass
        self.root.after(150, self._poll_events)

    def _begin_job(self, function, description: str) -> None:
        if self.busy:
            return
        self.events.put(("busy", True))
        self._set_status(description)
        self.worker = threading.Thread(target=self._run_job, args=(function,), daemon=True)
        self.worker.start()

    def _run_job(self, function) -> None:
        try:
            function()
        except Exception as exc:
            self._log(f"ERROR: {exc}")
            self.events.put(("error", str(exc)))
            self._set_status("Failed")
        finally:
            self.events.put(("busy", False))

    def _quality_selector(self) -> str:
        q = str(self._var("quality").get())
        height = {"1080p max": 1080, "720p max": 720, "480p max": 480, "360p max": 360}.get(q)
        if height is None:
            return "bv*+ba/best"
        return f"bestvideo[height<={height}]+bestaudio/best[height<={height}]/best"

    @staticmethod
    def _validate_download_url(url: str) -> None:
        parsed = urllib.parse.urlparse(url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Enter a complete http(s) URL.")
        host = parsed.hostname.lower().rstrip(".")
        allowed = ("youtube.com", "youtu.be", "youtube-nocookie.com", "instagram.com", "instagr.am")
        if not any(host == domain or host.endswith("." + domain) for domain in allowed):
            raise ValueError("This app accepts YouTube or Instagram URLs only.")

    def _start_download(self) -> None:
        url = str(self._var("url").get()).strip()
        try:
            self._validate_download_url(url)
            self._output_folder()
            self._validate_settings(str(self._var("mode").get()).lower())
        except Exception as exc:
            messagebox.showerror("Check settings", str(exc))
            return
        self._begin_job(lambda: self._download_and_process(url), "Downloading…")

    def _start_local(self) -> None:
        path_text = str(self._var("local_file").get()).strip()
        try:
            path = Path(path_text).expanduser()
            if not path.is_file():
                raise ValueError("Choose an existing local media file first.")
            self._output_folder()
            self._validate_settings(str(self._var("mode").get()).lower())
        except Exception as exc:
            messagebox.showerror("Check settings", str(exc))
            return
        self._begin_job(lambda: self._process_local(path), "Processing local file…")

    def _output_folder(self) -> Path:
        text = str(self._var("output_dir").get()).strip()
        if not text:
            raise ValueError("Choose an output folder.")
        folder = Path(text).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _validate_settings(self, mode: str) -> None:
        if not shutil.which("ffmpeg"):
            raise ValueError("FFmpeg was not found. Install FFmpeg and make sure 'ffmpeg' is on PATH.")
        if mode not in ("video", "audio"):
            raise ValueError("Output type must be Video or Audio.")
        prefixes = ["v"] if mode == "video" else ["a"]
        if mode == "video" and bool(self._var("export_audio").get()):
            prefixes.append("a")
        for prefix in prefixes:
            start = parse_time(str(self._var(f"{prefix}_start").get()))
            end = parse_time(str(self._var(f"{prefix}_end").get()))
            if start is not None and end is not None and end <= start:
                raise ValueError("End time must be greater than start time.")
            speed = float(str(self._var(f"{prefix}_speed").get()))
            volume = float(str(self._var(f"{prefix}_volume").get()))
            fade_in = float(str(self._var(f"{prefix}_fade_in").get()))
            fade_out = float(str(self._var(f"{prefix}_fade_out").get()))
            if not 0.25 <= speed <= 4:
                raise ValueError("Speed must be between 0.25 and 4.0.")
            if not 0 <= volume <= 300:
                raise ValueError("Volume must be between 0 and 300%.")
            if min(fade_in, fade_out) < 0:
                raise ValueError("Fade durations cannot be negative.")
        if mode == "video":
            for key, lo, hi in (("v_brightness", -1, 1), ("v_contrast", 0, 2), ("v_saturation", 0, 3)):
                value = float(str(self._var(key).get()))
                if not lo <= value <= hi:
                    raise ValueError(f"{key.removeprefix('v_').title()} must be between {lo} and {hi}.")

    def _download_and_process(self, url: str) -> None:
        try:
            import yt_dlp
        except ImportError as exc:
            raise RuntimeError("Python package yt-dlp is missing. Install it with: python3 -m pip install -U yt-dlp") from exc
        mode = str(self._var("mode").get()).lower()
        folder = self._output_folder()
        requested_name = str(self._var("output_name").get()).strip()
        with tempfile.TemporaryDirectory(prefix="media_studio_") as temp:
            temp_dir = Path(temp)
            self._set_status("Downloading…")
            self._log("Starting download…")
            ydl_opts: dict[str, object] = {
                "outtmpl": str(temp_dir / "source.%(ext)s"),
                "noplaylist": True,
                "quiet": True,
                "no_warnings": False,
                "progress_hooks": [self._download_progress],
                "retries": 3,
                "fragment_retries": 3,
            }
            if mode == "audio":
                ydl_opts["format"] = "bestaudio/best"
            else:
                ydl_opts["format"] = self._quality_selector()
                ydl_opts["merge_output_format"] = "mkv"
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                if not info:
                    raise RuntimeError("yt-dlp could not retrieve media information from this URL.")
                title = str(info.get("title") or "downloaded_media")
            candidates = [p for p in temp_dir.glob("source.*") if p.is_file() and not p.name.endswith((".part", ".ytdl"))]
            if not candidates:
                candidates = [p for p in temp_dir.iterdir() if p.is_file() and not p.name.endswith((".part", ".ytdl"))]
            if not candidates:
                raise RuntimeError("The downloader finished but no media file was found.")
            source = max(candidates, key=lambda p: p.stat().st_size)
            base = safe_filename(requested_name or title)
            self._log(f"Downloaded source: {source.suffix or 'media'}")
            if mode == "video":
                out = self._process_media(source, folder, base, "video")
                completed = [out]
                if bool(self._var("export_audio").get()):
                    try:
                        audio_out = self._process_media(source, folder, base + "_audio", "audio")
                        completed.append(audio_out)
                    except Exception as exc:
                        self._log(f"Video saved, but separate audio export failed: {exc}")
                        raise RuntimeError(f"Video was saved to {out}, but separate audio export failed: {exc}") from exc
            else:
                completed = [self._process_media(source, folder, base, "audio")]
            self._log("Completed: " + ", ".join(str(p) for p in completed))
            self._set_status("Completed")
            self.events.put(("done", "Saved file(s):\n" + "\n".join(str(p) for p in completed)))

    def _download_progress(self, data: dict) -> None:
        status = data.get("status")
        if status == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            downloaded = data.get("downloaded_bytes") or 0
            if total:
                pct = int(min(100, downloaded * 100 / total))
                if pct in (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
                    self._set_status(f"Downloading… {pct}%")
        elif status == "finished":
            self._log("Download transfer complete; finalizing media…")

    def _process_local(self, source: Path) -> None:
        mode = str(self._var("mode").get()).lower()
        folder = self._output_folder()
        requested_name = str(self._var("output_name").get()).strip()
        base = safe_filename(requested_name or source.stem)
        out = self._process_media(source, folder, base, mode)
        completed = [out]
        if mode == "video" and bool(self._var("export_audio").get()):
            completed.append(self._process_media(source, folder, base + "_audio", "audio"))
        self._log("Completed: " + ", ".join(str(p) for p in completed))
        self._set_status("Completed")
        self.events.put(("done", "Saved file(s):\n" + "\n".join(str(p) for p in completed)))

    def _get_settings(self, kind: str) -> dict[str, object]:
        prefix = "v" if kind == "video" else "a"
        start = parse_time(str(self._var(f"{prefix}_start").get()))
        end = parse_time(str(self._var(f"{prefix}_end").get()))
        return {
            "kind": kind,
            "start": start,
            "end": end,
            "speed": float(str(self._var(f"{prefix}_speed").get())),
            "volume": float(str(self._var(f"{prefix}_volume").get())),
            "fade_in": float(str(self._var(f"{prefix}_fade_in").get())),
            "fade_out": float(str(self._var(f"{prefix}_fade_out").get())),
            "normalize": bool(self._var(f"{prefix}_normalize").get()),
            "denoise": bool(self._var(f"{prefix}_denoise").get()),
            "resize": str(self._var("v_resize").get()),
            "crop": str(self._var("v_crop").get()),
            "rotate": str(self._var("v_rotate").get()),
            "brightness": float(str(self._var("v_brightness").get())),
            "contrast": float(str(self._var("v_contrast").get())),
            "saturation": float(str(self._var("v_saturation").get())),
            "sample_rate": str(self._var("a_sample_rate").get()),
            "channels": str(self._var("a_channels").get()),
            "title": str(self._var("a_title").get()).strip(),
            "artist": str(self._var("a_artist").get()).strip(),
        }

    def _process_media(self, source: Path, folder: Path, base: str, kind: str) -> Path:
        if not source.is_file():
            raise FileNotFoundError(f"Input file not found: {source}")
        duration, stream_types = probe_media(source)
        if kind == "audio" and stream_types and "audio" not in stream_types:
            raise RuntimeError("The selected input file does not contain an audio stream.")
        settings = self._get_settings(kind)
        start = settings["start"]
        end = settings["end"]
        start_s = float(start or 0.0)
        if end is not None and start_s >= float(end):
            raise ValueError("End time must be greater than start time.")
        trimmed_duration = (float(end) - start_s) if end is not None else (duration - start_s if duration is not None else None)
        if trimmed_duration is not None and trimmed_duration <= 0:
            raise ValueError("The selected start/end time leaves no media to process.")
        speed = float(settings["speed"])
        output_duration = trimmed_duration / speed if trimmed_duration is not None else None
        if float(settings["fade_out"]) > 0 and output_duration is None:
            raise RuntimeError("Could not determine media duration for fade-out. Check that ffprobe is installed.")

        if kind == "video":
            extension = str(self._var("video_format").get()).lower()
        else:
            extension = str(self._var("audio_format").get()).lower()
        output = unique_path(folder, base, extension)
        cmd = ["ffmpeg", "-hide_banner", "-y", "-loglevel", "error"]
        if start_s > 0:
            cmd += ["-ss", f"{start_s:.3f}"]
        if trimmed_duration is not None:
            cmd += ["-t", f"{trimmed_duration:.3f}"]
        cmd += ["-i", str(source), "-map_metadata", "0", "-sn", "-dn"]

        audio_filters: list[str] = []
        audio_filters.extend(atempo_filters(speed))
        if bool(settings["normalize"]):
            audio_filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")
        volume_factor = float(settings["volume"]) / 100.0
        audio_filters.append(f"volume={volume_factor:.4f}")
        if bool(settings["denoise"]):
            audio_filters.append("afftdn=nf=-25")
        fade_in = float(settings["fade_in"])
        fade_out = float(settings["fade_out"])
        if fade_in > 0:
            audio_filters.append(f"afade=t=in:st=0:d={fade_in:.3f}")
        if fade_out > 0 and output_duration is not None:
            actual_fade_out = min(fade_out, output_duration)
            audio_filters.append(f"afade=t=out:st={max(0, output_duration - actual_fade_out):.3f}:d={actual_fade_out:.3f}")

        if kind == "audio":
            cmd += ["-vn", "-map", "0:a:0"]
            if audio_filters:
                cmd += ["-af", ",".join(audio_filters)]
            self._audio_codec_args(cmd, extension)
            sample_rate = str(settings["sample_rate"])
            if sample_rate != "Keep":
                cmd += ["-ar", sample_rate]
            channels = str(settings["channels"])
            if channels == "Mono":
                cmd += ["-ac", "1"]
            elif channels == "Stereo":
                cmd += ["-ac", "2"]
            title = str(settings["title"])
            artist = str(settings["artist"])
            if title:
                cmd += ["-metadata", f"title={title}"]
            if artist:
                cmd += ["-metadata", f"artist={artist}"]
        else:
            video_filters: list[str] = []
            if abs(speed - 1.0) > 0.0001:
                video_filters.append(f"setpts=PTS/{speed:.5f}")
            rotation = str(settings["rotate"])
            if rotation == "90° clockwise":
                video_filters.append("transpose=1")
            elif rotation == "90° counterclockwise":
                video_filters.append("transpose=2")
            elif rotation == "180°":
                video_filters.extend(["hflip", "vflip"])
            crop = str(settings["crop"])
            ratios = {"16:9": 16 / 9, "9:16 (vertical)": 9 / 16, "1:1 (square)": 1.0}
            if crop in ratios:
                ratio = ratios[crop]
                r = f"{ratio:.8f}"
                video_filters.append(
                    f"crop=w='if(gt(iw/ih,{r}),ih*{r},iw)':h='if(gt(iw/ih,{r}),ih,iw/{r})':x='(iw-ow)/2':y='(ih-oh)/2'"
                )
            resize_heights = {"1080p height": 1080, "720p height": 720, "480p height": 480, "360p height": 360}
            resize = str(settings["resize"])
            if resize in resize_heights:
                video_filters.append(f"scale=-2:{resize_heights[resize]}")
            brightness = float(settings["brightness"])
            contrast = float(settings["contrast"])
            saturation = float(settings["saturation"])
            if abs(brightness) > 0.0001 or abs(contrast - 1.0) > 0.0001 or abs(saturation - 1.0) > 0.0001:
                video_filters.append(f"eq=brightness={brightness:.4f}:contrast={contrast:.4f}:saturation={saturation:.4f}")
            if fade_in > 0:
                video_filters.append(f"fade=t=in:st=0:d={fade_in:.3f}")
            if fade_out > 0 and output_duration is not None:
                actual_fade_out = min(fade_out, output_duration)
                video_filters.append(f"fade=t=out:st={max(0, output_duration - actual_fade_out):.3f}:d={actual_fade_out:.3f}")
            cmd += ["-map", "0:v:0", "-map", "0:a?"]
            if video_filters:
                cmd += ["-vf", ",".join(video_filters)]
            if audio_filters:
                cmd += ["-af", ",".join(audio_filters)]
            if extension == "webm":
                cmd += ["-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0", "-c:a", "libopus", "-b:a", str(self._var("bitrate").get())]
            else:
                crf = {"High quality (18)": "18", "Balanced (23)": "23", "Smaller file (28)": "28"}.get(str(self._var("crf").get()), "23")
                cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", crf, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", str(self._var("bitrate").get())]
                if extension in ("mp4", "mov"):
                    cmd += ["-movflags", "+faststart"]
        cmd += [str(output)]
        self._log(f"Processing {kind}: {source.name} → {output.name}")
        self._set_status(f"Editing {kind}…")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "FFmpeg failed without an error message.").strip()
            raise RuntimeError(f"FFmpeg could not process '{source.name}'.\n{detail[-2200:]}")
        if not output.exists() or output.stat().st_size == 0:
            raise RuntimeError("FFmpeg returned success but the output file is missing or empty.")
        return output

    def _audio_codec_args(self, cmd: list[str], extension: str) -> None:
        bitrate = str(self._var("bitrate").get())
        if extension == "mp3":
            cmd += ["-c:a", "libmp3lame", "-b:a", bitrate]
        elif extension == "m4a":
            cmd += ["-c:a", "aac", "-b:a", bitrate]
        elif extension == "wav":
            cmd += ["-c:a", "pcm_s16le"]
        elif extension == "opus":
            cmd += ["-c:a", "libopus", "-b:a", bitrate]
        else:
            raise ValueError(f"Unsupported audio format: {extension}")

    def _ask_ollama(self) -> None:
        prompt = self.ai_text.get("1.0", "end").strip()
        model = str(self._var("model").get()).strip()
        if not prompt:
            messagebox.showerror("Ollama Assistant", "Enter an edit request first.")
            return
        if not model:
            messagebox.showerror("Ollama Assistant", "Enter an Ollama model name, such as llama3.2:3b.")
            return
        self._set_status("Asking Ollama…")
        self._log("Sending edit request to the local Ollama API…")
        threading.Thread(target=self._ollama_worker, args=(model, prompt), daemon=True).start()

    def _ollama_worker(self, model: str, prompt: str) -> None:
        allowed = {
            "mode": "Video or Audio",
            "quality": list(QUALITIES),
            "video_format": list(VIDEO_FORMATS),
            "audio_format": list(AUDIO_FORMATS),
            "bitrate": list(BITRATES),
            "crf": list(CRF_OPTIONS),
            "video": {"start": "time string", "end": "time string", "speed": "0.25-4.0", "volume": "0-300", "fade_in": "seconds", "fade_out": "seconds", "normalize": "boolean", "denoise": "boolean", "resize": list(RESIZE_OPTIONS), "crop": list(CROP_OPTIONS), "rotate": list(ROTATE_OPTIONS), "brightness": "-1 to 1", "contrast": "0 to 2", "saturation": "0 to 3"},
            "audio": {"start": "time string", "end": "time string", "speed": "0.25-4.0", "volume": "0-300", "fade_in": "seconds", "fade_out": "seconds", "normalize": "boolean", "denoise": "boolean", "sample_rate": list(SAMPLE_RATES), "channels": list(CHANNEL_OPTIONS), "title": "string", "artist": "string"},
        }
        system = (
            "You are a media-edit settings assistant. Convert the user's request into a single JSON object only. "
            "Do not provide shell commands, code, URLs, download instructions, or explanations. "
            "Only use the keys and choices listed in the schema below. Do not invent download permissions. "
            "If the user does not specify a field, use the default values shown in the example. "
            "Return numeric fields as numbers, checkboxes as booleans, and start/end as strings.\nSchema/choices:\n" + json.dumps(allowed)
        )
        example = {
            "mode": "Video", "quality": "Best available", "video_format": "mp4", "audio_format": "mp3", "bitrate": "192k", "crf": "Balanced (23)",
            "video": {"start": "", "end": "", "speed": 1.0, "volume": 100, "fade_in": 0, "fade_out": 0, "normalize": False, "denoise": False, "resize": "Keep original", "crop": "None", "rotate": "0°", "brightness": 0, "contrast": 1, "saturation": 1},
            "audio": {"start": "", "end": "", "speed": 1.0, "volume": 100, "fade_in": 0, "fade_out": 0, "normalize": False, "denoise": False, "sample_rate": "Keep", "channels": "Keep", "title": "", "artist": ""},
        }
        request_data = json.dumps({"model": model, "system": system, "prompt": prompt + "\nReturn only a JSON object matching this default structure:\n" + json.dumps(example), "stream": False, "format": "json", "options": {"temperature": 0}}).encode("utf-8")
        req = urllib.request.Request("http://localhost:11434/api/generate", data=request_data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                payload = json.loads(response.read().decode("utf-8"))
            raw = payload.get("response", "")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Ollama did not return a JSON object.")
            self.events.put(("ai_settings", data))
            self._set_status("Ollama suggestions ready")
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            self.events.put(("ai_error", f"Could not reach Ollama at http://localhost:11434. Start Ollama and pull your model first.\nDetails: {reason}"))
            self._set_status("Ollama unavailable")
        except (json.JSONDecodeError, ValueError, TimeoutError) as exc:
            self.events.put(("ai_error", f"Could not parse Ollama's response: {exc}"))
            self._set_status("Ollama response error")
        except Exception as exc:
            self.events.put(("ai_error", str(exc)))
            self._set_status("Ollama failed")

    def _apply_ai_settings(self, data: dict) -> None:
        choices = {
            "mode": ["Video", "Audio"], "quality": list(QUALITIES), "video_format": list(VIDEO_FORMATS),
            "audio_format": list(AUDIO_FORMATS), "bitrate": list(BITRATES), "crf": list(CRF_OPTIONS),
        }
        for key, options in choices.items():
            value = data.get(key)
            if isinstance(value, str) and value in options:
                self._var(key).set(value)
        mapping = {
            "video": {"start": "v_start", "end": "v_end", "speed": "v_speed", "volume": "v_volume", "fade_in": "v_fade_in", "fade_out": "v_fade_out", "normalize": "v_normalize", "denoise": "v_denoise", "resize": "v_resize", "crop": "v_crop", "rotate": "v_rotate", "brightness": "v_brightness", "contrast": "v_contrast", "saturation": "v_saturation"},
            "audio": {"start": "a_start", "end": "a_end", "speed": "a_speed", "volume": "a_volume", "fade_in": "a_fade_in", "fade_out": "a_fade_out", "normalize": "a_normalize", "denoise": "a_denoise", "sample_rate": "a_sample_rate", "channels": "a_channels", "title": "a_title", "artist": "a_artist"},
        }
        for section, field_map in mapping.items():
            values = data.get(section, {})
            if not isinstance(values, dict):
                continue
            for incoming, target in field_map.items():
                if incoming not in values:
                    continue
                value = values[incoming]
                if target in ("v_normalize", "v_denoise", "a_normalize", "a_denoise"):
                    if isinstance(value, bool):
                        self._var(target).set(value)
                elif target in ("v_resize",):
                    if value in RESIZE_OPTIONS:
                        self._var(target).set(value)
                elif target == "v_crop":
                    if value in CROP_OPTIONS:
                        self._var(target).set(value)
                elif target == "v_rotate":
                    if value in ROTATE_OPTIONS:
                        self._var(target).set(value)
                elif target == "a_sample_rate":
                    if value in SAMPLE_RATES:
                        self._var(target).set(value)
                elif target == "a_channels":
                    if value in CHANNEL_OPTIONS:
                        self._var(target).set(value)
                elif target in ("v_start", "v_end", "a_start", "a_end", "a_title", "a_artist"):
                    self._var(target).set(str(value)[:150])
                else:
                    try:
                        number = float(value)
                        ranges = {"v_speed": (0.25, 4), "a_speed": (0.25, 4), "v_volume": (0, 300), "a_volume": (0, 300), "v_fade_in": (0, 3600), "v_fade_out": (0, 3600), "a_fade_in": (0, 3600), "a_fade_out": (0, 3600), "v_brightness": (-1, 1), "v_contrast": (0, 2), "v_saturation": (0, 3)}
                        low, high = ranges.get(target, (-1e6, 1e6))
                        if low <= number <= high:
                            self._var(target).set(str(number))
                    except (ValueError, TypeError):
                        pass
        self._log("Ollama populated the settings. Review them before processing media.")
        self._status_var().set("Review Ollama settings")
        messagebox.showinfo("Ollama Assistant", "Settings filled from Ollama. Review the tabs and values before processing.")


def main() -> None:
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    MediaStudio(root)
    root.mainloop()


if __name__ == "__main__":
    main()
