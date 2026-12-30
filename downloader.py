#!/usr/bin/env python3
"""Ollama YouTube Downloader — playlist selection and sequential downloads.

Only download content you own or are authorized to download. This application
does not bypass YouTube sign-in, bot checks, private-video restrictions, or
other access controls.
"""
from __future__ import annotations

import queue
import shutil
import threading
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import requests
import yt_dlp

APP_TITLE = "Ollama YouTube Downloader"
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2"
DEFAULT_OUTPUT_DIR = Path("/Volumes/SANDISK/5_DS & Programming")
MIN_FREE_SPACE_GB = 1.0
CHROME_PROFILE_DIR = (
    Path.home() / "Library" / "Application Support" / "Google"
    / "Chrome" / "Profile 5"
)
MAX_HEIGHTS = {
    "Best available": None, "1080p": 1080, "1440p (2K)": 1440,
    "2160p (4K)": 2160, "4320p (8K)": 4320,
}


def is_playlist_url(url: str) -> bool:
    parsed = urlparse(url)
    return bool(parse_qs(parsed.query).get("list")) or parsed.path.rstrip("/").endswith("playlist")


def video_url_for(entry: dict) -> str:
    webpage_url = entry.get("webpage_url")
    if webpage_url and "youtube.com/watch" in webpage_url:
        return webpage_url
    video_id = str(entry.get("id") or "")
    if video_id:
        return f"https://www.youtube.com/watch?v={video_id}"
    candidate = entry.get("url")
    if candidate and str(candidate).startswith("http"):
        return str(candidate)
    raise ValueError("Playlist entry has no usable video ID or URL.")


class DownloaderApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1040x900")
        self.root.minsize(820, 700)
        self.events = queue.Queue()
        self.is_downloading = False
        self.is_loading_playlist = False
        self.worker_thread = None

        self.url_var = tk.StringVar()
        self.quality_var = tk.StringVar(value="Best available")
        self.playlist_var = tk.BooleanVar(value=False)
        self.chrome_cookies_var = tk.BooleanVar(value=False)
        self.output_var = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        self.status_var = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0)
        self.selection_var = tk.StringVar(value="0 videos selected")
        self.playlist_items = {}
        self.selected_ids = set()

        self._build_ui()
        self.root.after(100, self._process_events)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="YouTube Video Downloader",
                  font=("Helvetica", 19, "bold")).pack(anchor="w")
        ttk.Label(outer, text="AI-assisted quality selection powered by local Ollama").pack(
            anchor="w", pady=(3, 10))
        ttk.Label(outer, text="YouTube video or playlist URL").pack(anchor="w")
        ttk.Entry(outer, textvariable=self.url_var).pack(fill="x", pady=(4, 10))

        settings = ttk.LabelFrame(outer, text="Download settings", padding=10)
        settings.pack(fill="x", pady=(0, 9))
        row = ttk.Frame(settings)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Video quality:", width=16).pack(side="left")
        ttk.Combobox(row, textvariable=self.quality_var,
                     values=["AI choose", *MAX_HEIGHTS.keys()],
                     state="readonly", width=20).pack(side="left")
        ttk.Checkbutton(row, text="Playlist mode", variable=self.playlist_var).pack(
            side="left", padx=14)
        row = ttk.Frame(settings)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Ollama model:", width=16).pack(side="left")
        ttk.Entry(row, textvariable=self.model_var, width=23).pack(side="left")
        ttk.Label(row, text="(used for AI choose)").pack(side="left", padx=8)
        ttk.Checkbutton(
            settings,
            text="Use Chrome Profile 5 cookies (quit Chrome completely first)",
            variable=self.chrome_cookies_var).pack(anchor="w", pady=(5, 3))
        row = ttk.Frame(settings)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Save folder:", width=16).pack(side="left")
        ttk.Entry(row, textvariable=self.output_var).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse…", command=self._browse).pack(side="left", padx=8)

        box = ttk.LabelFrame(outer, text="Playlist videos — select what to download", padding=9)
        box.pack(fill="both", expand=True, pady=(0, 9))
        actions = ttk.Frame(box)
        actions.pack(fill="x", pady=(0, 6))
        self.load_button = ttk.Button(actions, text="Load playlist", command=self._load_playlist)
        self.load_button.pack(side="left")
        ttk.Button(actions, text="Select all", command=self._select_all).pack(side="left", padx=6)
        ttk.Button(actions, text="Clear selection", command=self._clear_selection).pack(side="left")
        ttk.Label(actions, textvariable=self.selection_var).pack(side="right")

        frame = ttk.Frame(box)
        frame.pack(fill="both", expand=True)
        cols = ("selected", "title", "duration", "video_id")
        self.video_tree = ttk.Treeview(frame, columns=cols, show="headings",
                                       selectmode="browse", height=9)
        for col, heading in zip(cols, ("Get", "Video name", "Duration", "Video ID")):
            self.video_tree.heading(col, text=heading)
        self.video_tree.column("selected", width=48, stretch=False, anchor="center")
        self.video_tree.column("title", width=470, minwidth=200)
        self.video_tree.column("duration", width=85, stretch=False, anchor="center")
        self.video_tree.column("video_id", width=130, stretch=False)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.video_tree.yview)
        self.video_tree.configure(yscrollcommand=scroll.set)
        self.video_tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.video_tree.bind("<Button-1>", self._on_tree_click)
        self.video_tree.bind("<<TreeviewSelect>>", self._show_description)

        descbox = ttk.LabelFrame(box, text="Selected video description")
        descbox.pack(fill="x", pady=(7, 0))
        self.description = tk.Text(descbox, height=5, wrap="word", state="disabled")
        dscroll = ttk.Scrollbar(descbox, orient="vertical", command=self.description.yview)
        self.description.configure(yscrollcommand=dscroll.set)
        self.description.pack(side="left", fill="both", expand=True)
        dscroll.pack(side="right", fill="y")

        row = ttk.Frame(outer)
        row.pack(fill="x", pady=(0, 7))
        self.download_button = ttk.Button(row, text="Download selected",
                                          command=self._start_download)
        self.download_button.pack(side="left")
        ttk.Button(row, text="Clear activity", command=self._clear_log).pack(side="left", padx=8)
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w")
        ttk.Progressbar(outer, variable=self.progress_var, maximum=100).pack(
            fill="x", pady=(4, 8))
        ttk.Label(outer, text="Activity").pack(anchor="w")
        self.log = tk.Text(outer, height=8, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=False, pady=(4, 0))
        ttk.Label(
            outer,
            text="Only checked playlist videos are downloaded. Files are saved as MP4. "
                 "FFmpeg is required; available resolution depends on the source.",
            wraplength=980).pack(anchor="w", pady=(7, 0))

    def _browse(self):
        current = Path(self.output_var.get()).expanduser()
        folder = filedialog.askdirectory(initialdir=str(current if current.is_dir() else Path.home()))
        if folder:
            self.output_var.set(folder)

    def _append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", str(text).rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _set_description(self, text):
        self.description.configure(state="normal")
        self.description.delete("1.0", "end")
        self.description.insert("1.0", text)
        self.description.configure(state="disabled")

    def _update_selection_count(self):
        self.selection_var.set(
            f"{len(self.selected_ids)} of {len(self.playlist_items)} videos selected")

    def _cookie_options(self, enabled):
        if not enabled:
            return {}
        return {"cookiesfrombrowser": ("chrome", "Profile 5", None, None)}

    def _check_cookie_db(self):
        db = CHROME_PROFILE_DIR / "Network" / "Cookies"
        if not CHROME_PROFILE_DIR.is_dir() or not db.is_file():
            messagebox.showerror("Chrome Profile 5 not found", f"Cookie database not found:\n{db}")
            return False
        return True

    def _load_playlist(self):
        if self.is_loading_playlist or self.is_downloading:
            return
        url = self.url_var.get().strip()
        if not url.startswith(("https://", "http://")):
            messagebox.showwarning("Missing URL", "Paste a YouTube playlist URL first.")
            return
        if not is_playlist_url(url):
            messagebox.showwarning("Playlist URL required", "Paste a URL containing list=.")
            return
        if self.chrome_cookies_var.get() and not self._check_cookie_db():
            return
        self.is_loading_playlist = True
        self.load_button.configure(state="disabled")
        self.status_var.set("Reading playlist information…")
        self._append_log("Reading playlist videos and descriptions…")
        self.worker_thread = threading.Thread(
            target=self._playlist_worker, args=(url, self.chrome_cookies_var.get()), daemon=True)
        self.worker_thread.start()

    def _playlist_worker(self, url, use_cookies):
        try:
            opts = {
                "skip_download": True, "extract_flat": False, "ignoreerrors": True,
                "quiet": True, "no_warnings": False, "lazy_playlist": False,
                "logger": self._make_logger(), **self._cookie_options(use_cookies)}
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
            if not info:
                raise RuntimeError("YouTube did not return playlist information.")
            entries = info.get("entries")
            if entries is None:
                entries = [info]
            videos = []
            for entry in entries:
                if not entry:
                    continue
                vid = str(entry.get("id") or "")
                if not vid:
                    continue
                videos.append({
                    "id": vid,
                    "title": str(entry.get("title") or f"Untitled video ({vid})"),
                    "duration": entry.get("duration"),
                    "description": str(entry.get("description") or "No description was provided."),
                    "url": video_url_for(entry),
                })
            if not videos:
                raise RuntimeError(
                    "No playlist entries could be read. Check URL, availability, "
                    "and YouTube sign-in requirements.")
            self.events.put(("playlist_loaded", videos))
        except Exception as exc:
            self.events.put(("playlist_error", str(exc)))

    @staticmethod
    def _format_duration(seconds):
        if seconds is None:
            return "—"
        try:
            seconds = int(seconds)
        except (TypeError, ValueError):
            return "—"
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

    def _populate_playlist(self, videos):
        self.playlist_items.clear()
        self.selected_ids.clear()
        for iid in self.video_tree.get_children():
            self.video_tree.delete(iid)
        for video in videos:
            vid = video["id"]
            self.playlist_items[vid] = video
            self.video_tree.insert("", "end", iid=vid, values=(
                "☐", video["title"], self._format_duration(video["duration"]), vid))
        self._set_description("Select a video to read its description. Tick Get for downloads.")
        self._update_selection_count()
        self.status_var.set(f"Loaded {len(videos)} playlist video(s).")
        self._append_log(f"Loaded {len(videos)} video(s). Nothing downloaded yet.")

    def _on_tree_click(self, event):
        if self.video_tree.identify("region", event.x, event.y) != "cell":
            return
        if self.video_tree.identify_column(event.x) != "#1":
            return
        iid = self.video_tree.identify_row(event.y)
        if not iid:
            return
        if iid in self.selected_ids:
            self.selected_ids.remove(iid)
            mark = "☐"
        else:
            self.selected_ids.add(iid)
            mark = "☑"
        values = list(self.video_tree.item(iid, "values"))
        values[0] = mark
        self.video_tree.item(iid, values=values)
        self._update_selection_count()
        return "break"

    def _show_description(self, _event=None):
        selected = self.video_tree.selection()
        if selected and selected[0] in self.playlist_items:
            video = self.playlist_items[selected[0]]
            self._set_description(video["title"] + "\n\n" + video["description"])

    def _select_all(self):
        self.selected_ids = set(self.playlist_items)
        for vid in self.playlist_items:
            values = list(self.video_tree.item(vid, "values"))
            values[0] = "☑"
            self.video_tree.item(vid, values=values)
        self._update_selection_count()

    def _clear_selection(self):
        self.selected_ids.clear()
        for vid in self.playlist_items:
            values = list(self.video_tree.item(vid, "values"))
            values[0] = "☐"
            self.video_tree.item(vid, values=values)
        self._update_selection_count()

    def _start_download(self):
        if self.is_downloading or self.is_loading_playlist:
            return
        url = self.url_var.get().strip()
        if not url.startswith(("https://", "http://")):
            messagebox.showwarning("Invalid URL", "Paste a complete YouTube URL.")
            return
        playlist_mode = self.playlist_var.get() or is_playlist_url(url)
        if playlist_mode:
            if not self.playlist_items:
                messagebox.showwarning("Load playlist first", "Click Load playlist first.")
                return
            selected = [self.playlist_items[v] for v in self.playlist_items
                        if v in self.selected_ids]
            if not selected:
                messagebox.showwarning("No videos selected", "Tick at least one video.")
                return
        else:
            selected = [{"id": "", "title": "Single video", "url": url}]
        output = Path(self.output_var.get().strip()).expanduser()
        if not str(output):
            messagebox.showwarning("Missing folder", "Choose a save folder.")
            return
        if str(output).startswith("/Volumes/") and not output.exists():
            messagebox.showerror("USB drive not found",
                                 "Connect the drive or use Browse to select its mounted folder.")
            return
        try:
            output.mkdir(parents=True, exist_ok=True)
            test = output / ".ollama_write_test"
            test.touch(exist_ok=True)
            test.unlink(missing_ok=True)
            free_gb = shutil.disk_usage(output).free / (1024 ** 3)
            if free_gb < MIN_FREE_SPACE_GB:
                messagebox.showerror("Not enough space",
                                     f"Only {free_gb:.2f} GB is free on this drive.")
                return
        except OSError as exc:
            messagebox.showerror("Folder access error", str(exc))
            return
        if not shutil.which("ffmpeg"):
            messagebox.showerror("FFmpeg not found", "Install it with:\n\nbrew install ffmpeg")
            return
        if self.chrome_cookies_var.get() and not self._check_cookie_db():
            return

        settings = {
            "quality": self.quality_var.get(),
            "chrome_cookies": self.chrome_cookies_var.get(),
            "model": self.model_var.get().strip() or DEFAULT_MODEL}
        self.is_downloading = True
        self.download_button.configure(state="disabled")
        self.load_button.configure(state="disabled")
        self.progress_var.set(0)
        self.status_var.set("Preparing selected videos…")
        self._append_log(f"Selected {len(selected)} video(s). Save folder: {output}")
        self._append_log(f"Available free space: {free_gb:.1f} GB")
        self.worker_thread = threading.Thread(
            target=self._download_worker, args=(url, output, settings, selected), daemon=True)
        self.worker_thread.start()

    def _choose_quality_with_ollama(self, url, model):
        prompt = (
            "Choose one label: Best available, 1080p, 1440p (2K), 2160p (4K), "
            "4320p (8K). Prefer Best available unless explicitly requested. URL: " + url)
        response = requests.post(
            OLLAMA_URL, json={"model": model, "prompt": prompt, "stream": False}, timeout=90)
        response.raise_for_status()
        answer = response.json().get("response", "").strip().lower()
        for key, label in (("4320", "4320p (8K)"), ("8k", "4320p (8K)"),
                           ("2160", "2160p (4K)"), ("4k", "2160p (4K)"),
                           ("1440", "1440p (2K)"), ("2k", "1440p (2K)"),
                           ("1080", "1080p")):
            if key in answer:
                return label
        return "Best available"

    @staticmethod
    def _format_selector(quality):
        height = MAX_HEIGHTS.get(quality)
        if height is None:
            return "bv*[ext=mp4]+ba[ext=m4a]/bv*+ba/b"
        return (f"bv*[height<={height}][ext=mp4]+ba[ext=m4a]/"
                f"bv*[height<={height}]+ba/b[height<={height}]")

    def _progress_hook(self, data):
        if data.get("status") == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            downloaded = data.get("downloaded_bytes", 0)
            pct = downloaded / total * 100 if total else 0.0
            self.events.put(("progress", pct, data.get("_speed_str", ""),
                             data.get("_eta_str", "")))
        elif data.get("status") == "finished":
            self.events.put(("log", "Media stream received; finalizing MP4…"))

    def _make_logger(self):
        app = self
        class GuiLogger:
            def debug(self, message):
                pass
            def warning(self, message):
                app.events.put(("log", "WARNING: " + str(message)))
            def error(self, message):
                app.events.put(("log", "ERROR: " + str(message)))
        return GuiLogger()

    def _download_worker(self, url, output_dir, settings, selected_items):
        try:
            quality = settings["quality"]
            if quality == "AI choose":
                self.events.put(("status", "Asking Ollama to select quality…"))
                try:
                    quality = self._choose_quality_with_ollama(url, settings["model"])
                except requests.RequestException as exc:
                    quality = "Best available"
                    self.events.put(("log", f"Ollama unavailable: {exc}; using Best available."))
            self.events.put(("log", f"Selected quality: {quality}"))
            temp_dir = output_dir / ".yt-dlp-temp"
            temp_dir.mkdir(parents=True, exist_ok=True)
            completed, failed = [], []

            for index, item in enumerate(selected_items, 1):
                vid = str(item.get("id") or "")
                title = str(item.get("title") or vid or "Single video")
                filename = vid or f"single_{index}"
                target = output_dir / f"{filename}.mp4"
                if target.exists() and target.stat().st_size > 0:
                    completed.append(title)
                    self.events.put(("log", f"ALREADY EXISTS — skipped: {title}"))
                    continue

                self.events.put(("progress", 0.0, "", ""))
                self.events.put(("status", f"Downloading {index} of {len(selected_items)}…"))
                self.events.put(("log", f"[{index}/{len(selected_items)}] {title}"))
                opts = {
                    "format": self._format_selector(quality),
                    "outtmpl": str(output_dir / f"{filename}.%(ext)s"),
                    "paths": {"home": str(output_dir), "temp": str(temp_dir)},
                    "merge_output_format": "mp4",
                    "postprocessors": [
                        {"key": "FFmpegVideoConvertor", "preferedformat": "mp4"}],
                    "noplaylist": True, "ignoreerrors": False,
                    "retries": 5, "fragment_retries": 5, "continuedl": True,
                    "overwrites": False, "windowsfilenames": False,
                    "progress_hooks": [self._progress_hook], "logger": self._make_logger(),
                    "quiet": True, "no_warnings": False,
                    "concurrent_fragment_downloads": 2, "file_access_retries": 3,
                    **self._cookie_options(settings["chrome_cookies"])}
                try:
                    with yt_dlp.YoutubeDL(opts) as ydl:
                        result = ydl.download([item["url"]])
                    if result == 0 and target.exists() and target.stat().st_size > 0:
                        completed.append(title)
                        self.events.put(("log", f"COMPLETED MP4: {title}"))
                    else:
                        failed.append(title)
                        self.events.put(("log", f"FAILED / MP4 not confirmed: {title}"))
                except Exception as exc:
                    failed.append(title)
                    self.events.put(("log", f"FAILED: {title}: {exc}"))

            if not completed:
                raise RuntimeError(
                    "No selected videos were confirmed as MP4 files. Check Activity. "
                    "Your earlier screenshot showed YouTube's 'Sign in to confirm "
                    "you're not a bot' message. The app cannot bypass that check; "
                    "try again later using normal authorized access.")
            summary = (f"Finished. {len(completed)} MP4 file(s) already present or "
                       f"downloaded out of {len(selected_items)} selected.\nSaved in: {output_dir}")
            if failed:
                summary += f"\nFailed/not confirmed: {len(failed)}. See Activity."
                self.events.put(("done_partial", summary))
            else:
                self.events.put(("done", summary))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "log":
                    self._append_log(event[1])
                elif kind == "status":
                    self.status_var.set(event[1])
                elif kind == "progress":
                    _, pct, speed, eta = event
                    self.progress_var.set(max(0, min(100, pct)))
                    self.status_var.set(f"Current video: {pct:.1f}%"
                                        + (f" | {speed}" if speed else "")
                                        + (f" | ETA {eta}" if eta else ""))
                elif kind == "playlist_loaded":
                    self._populate_playlist(event[1])
                    self.is_loading_playlist = False
                    self.load_button.configure(state="normal")
                elif kind == "playlist_error":
                    self.is_loading_playlist = False
                    self.load_button.configure(state="normal")
                    self.status_var.set("Could not load playlist")
                    self._append_log("PLAYLIST ERROR: " + event[1])
                    messagebox.showerror("Playlist loading failed", event[1])
                elif kind in ("done", "done_partial"):
                    self._append_log(event[1])
                    self.progress_var.set(100)
                    self.status_var.set("Finished" if kind == "done" else "Finished with some errors")
                    self._finish()
                    (messagebox.showinfo if kind == "done" else messagebox.showwarning)(
                        "Download result", event[1])
                elif kind == "error":
                    self._append_log("FATAL ERROR: " + event[1])
                    self.status_var.set("Download failed")
                    self._finish()
                    messagebox.showerror("Download failed", event[1])
        except queue.Empty:
            pass
        self.root.after(100, self._process_events)

    def _finish(self):
        self.is_downloading = False
        self.download_button.configure(state="normal")
        self.load_button.configure(state="normal")

    def _on_close(self):
        if self.is_downloading or self.is_loading_playlist:
            if not messagebox.askyesno("Task running", "A task is running. Close anyway?"):
                return
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "aqua" in style.theme_names():
            style.theme_use("aqua")
    except Exception:
        pass
    DownloaderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
