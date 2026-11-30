# ---------------- CUDA DLL setup (must run before importing faster_whisper) ----------------
import os
import site
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # avoids OpenMP duplicate-runtime problems


def _add_nvidia_dlls():
    """Make the pip-installed cuBLAS / cuDNN DLLs visible to Windows."""
    roots = list(site.getsitepackages()) + [
        os.path.join(sys.prefix, "Lib", "site-packages")
    ]
    seen = set()
    for root in roots:
        for sub in (r"nvidia\cublas\bin", r"nvidia\cudnn\bin"):
            d = os.path.join(root, sub)
            if d in seen or not os.path.isdir(d):
                continue
            seen.add(d)
            try:
                os.add_dll_directory(d)
            except (AttributeError, OSError):
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            print("Added DLL dir:", d, flush=True)


_add_nvidia_dlls()

# ---------------- Imports ----------------
import json
import queue
import threading
import time
import traceback
import tkinter as tk
from datetime import datetime
from tkinter import ttk

from faster_whisper import WhisperModel  # keep above vosk/sounddevice (native DLL load order)

import numpy as np
import sounddevice as sd
import soundfile as sf
from vosk import KaldiRecognizer, Model, SetLogLevel

from extract import extract_info

# ---------------- Config ----------------
SAMPLE_RATE = 16000
INPUT_DEVICE = 1
VOSK_MODEL_PATH = "vosk-model-small-en-in-0.4"
WHISPER_MODEL_NAME = "small.en"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
COUNTER_FILE = os.path.join(BASE_DIR, "patient_counter.txt")

# ---------------- Dark flat colors (no gradients) ----------------
BG = "#121212"
PANEL = "#1e1e1e"
CELL = "#262626"
TEXT = "#e6e6e6"
MUTED = "#9a9a9a"
BORDER = "#333333"
GREEN = "#2e9e44"
RED = "#e53935"
DISABLED = "#3a3a3a"
DISABLED_FG = "#777777"
BLUE = "#64b5f6"
SELECT = "#2f4f6f"

FONT = ("Segoe UI", 10)
FONT_BOLD = ("Segoe UI", 10, "bold")
FONT_SMALL = ("Segoe UI", 9)
FONT_TEXT = ("Segoe UI", 11)
FONT_BIG = ("Segoe UI", 15, "bold")
FONT_TIMER = ("Consolas", 18, "bold")
FONT_MONO = ("Consolas", 10)

VITAL_NAMES = ["Heart rate", "Blood pressure", "SpO2", "Resp. rate", "Temperature"]
EMPTY = "—"


def next_patient_id():
    """Increment a counter stored on disk and return an ID like PT-0001."""
    try:
        with open(COUNTER_FILE, "r") as f:
            n = int(f.read().strip())
    except (FileNotFoundError, ValueError):
        n = 0
    n += 1
    with open(COUNTER_FILE, "w") as f:
        f.write(str(n))
    return f"PT-{n:04d}"


def fmt_time(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def fmt_date(iso, short=False):
    try:
        dt = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return "—"
    return dt.strftime("%d %b %H:%M") if short else dt.strftime("%d %b %Y, %H:%M:%S")


class App:
    def __init__(self, root):
        self.root = root
        root.title("Speech to Text")
        root.geometry("1100x830")
        root.minsize(940, 720)
        root.configure(bg=BG)

        self.vosk_model = None
        self.whisper_model = None
        self.whisper_device = "?"
        self.stream = None
        self.audio_q = queue.Queue()
        self.ui_q = queue.Queue()
        self.recording = False
        self.busy = True
        self.start_time = 0.0

        self.vitals = {}
        self.symptoms = []
        self.patient_name = ""
        self.patient_age = ""
        self.reports = []

        os.makedirs(RECORDINGS_DIR, exist_ok=True)
        os.makedirs(REPORTS_DIR, exist_ok=True)

        self.setup_styles()
        self.build_ui()
        self.reset_fields()
        self.refresh_reports()
        self.show_view("session")

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        threading.Thread(target=self.load_models, daemon=True).start()
        self.poll_ui()

    # ---------- Styles ----------
    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Dark.Vertical.TScrollbar",
            background=DISABLED, troughcolor=PANEL, bordercolor=PANEL,
            lightcolor=DISABLED, darkcolor=DISABLED, arrowcolor=MUTED,
            relief="flat",
        )
        style.map("Dark.Vertical.TScrollbar",
                  background=[("active", "#4a4a4a")])

    # ---------- UI ----------
    def build_ui(self):
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        # Top bar
        top = tk.Frame(self.root, bg=BG)
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 8))

        self.start_btn = self.make_button(top, "Start", GREEN, self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = self.make_button(top, "Stop", RED, self.stop)
        self.stop_btn.pack(side="left", padx=(8, 0))

        self.tab_buttons = {}
        tabs = tk.Frame(top, bg=BG)
        tabs.pack(side="left", padx=(28, 0))
        for key, label in (("session", "Session"), ("reports", "Reports")):
            b = tk.Button(tabs, text=label, font=FONT_BOLD, relief="flat",
                          bd=0, padx=18, pady=8, cursor="hand2",
                          command=lambda k=key: self.show_view(k))
            b.pack(side="left", padx=(0, 4))
            self.tab_buttons[key] = b

        self.status = tk.Label(top, text="Loading models...", bg=BG, fg=MUTED,
                               font=FONT, anchor="e")
        self.status.pack(side="right", fill="x", expand=True)
        self.set_buttons(start=False, stop=False)

        # Views share the same cell; only one is shown at a time
        self.session_view = tk.Frame(self.root, bg=BG)
        self.reports_view = tk.Frame(self.root, bg=BG)
        self.build_session_view(self.session_view)
        self.build_reports_view(self.reports_view)

    def show_view(self, name):
        for view in (self.session_view, self.reports_view):
            view.grid_remove()
        view = self.session_view if name == "session" else self.reports_view
        view.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))
        for key, b in self.tab_buttons.items():
            active = key == name
            b.configure(bg=CELL if active else BG,
                        fg=TEXT if active else MUTED,
                        activebackground=CELL, activeforeground=TEXT)

    # ----- Session view -----
    def build_session_view(self, parent):
        parent.grid_columnconfigure(0, weight=3)
        parent.grid_columnconfigure(1, weight=2)
        parent.grid_rowconfigure(0, weight=1)

        left = tk.Frame(parent, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        tk.Label(left, text="Live (Vosk)", bg=BG, fg=TEXT, font=FONT_BOLD,
                 anchor="w").pack(fill="x", pady=(0, 4))
        frame, self.vosk_text = self.make_text_frame(left, height=8)
        frame.pack(fill="both", expand=True)

        self.live_label = tk.Label(left, text="", bg=PANEL, fg=BLUE,
                                   font=FONT_TEXT, anchor="w", justify="left",
                                   padx=8, pady=8, highlightthickness=1,
                                   highlightbackground=BORDER)
        self.live_label.pack(fill="x", pady=(6, 0))
        self.live_label.bind(
            "<Configure>",
            lambda e: self.live_label.configure(wraplength=max(e.width - 20, 100)))

        tk.Label(left, text="Final (faster-whisper)", bg=BG, fg=TEXT,
                 font=FONT_BOLD, anchor="w").pack(fill="x", pady=(14, 4))
        frame, self.whisper_text = self.make_text_frame(left, height=8)
        frame.pack(fill="both", expand=True)

        right = tk.Frame(parent, bg=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.build_session_panel(right)
        self.build_patient(right)
        self.build_vitals(right)
        self.build_symptoms(right)

    def build_session_panel(self, parent):
        wrap, body = self.make_section(parent, "Session")
        wrap.pack(fill="x")
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)

        cell = tk.Frame(body, bg=PANEL)
        cell.grid(row=0, column=0, sticky="w", padx=12, pady=10)
        tk.Label(cell, text="Patient ID", bg=PANEL, fg=MUTED,
                 font=FONT_SMALL).pack(anchor="w")
        self.patient_label = tk.Label(cell, text="—", bg=PANEL, fg=TEXT,
                                      font=FONT_BIG)
        self.patient_label.pack(anchor="w")

        cell = tk.Frame(body, bg=PANEL)
        cell.grid(row=0, column=1, sticky="w", padx=12, pady=10)
        tk.Label(cell, text="Recording time", bg=PANEL, fg=MUTED,
                 font=FONT_SMALL).pack(anchor="w")
        self.time_label = tk.Label(cell, text="00:00:00", bg=PANEL, fg=TEXT,
                                   font=FONT_TIMER)
        self.time_label.pack(anchor="w")

        self.file_label = tk.Label(body, text="Audio file: —", bg=PANEL,
                                   fg=MUTED, font=FONT_SMALL, anchor="w",
                                   justify="left")
        self.file_label.grid(row=1, column=0, columnspan=2, sticky="ew",
                             padx=12, pady=(0, 10))
        self.file_label.bind(
            "<Configure>",
            lambda e: self.file_label.configure(wraplength=max(e.width - 4, 100)))

    def build_patient(self, parent):
        wrap, body = self.make_section(parent, "Patient (from Whisper)")
        wrap.pack(fill="x", pady=(14, 0))
        body.grid_columnconfigure(0, weight=3, uniform="p")
        body.grid_columnconfigure(1, weight=1, uniform="p")

        cell = tk.Frame(body, bg=PANEL)
        cell.grid(row=0, column=0, sticky="w", padx=12, pady=10)
        tk.Label(cell, text="Name", bg=PANEL, fg=MUTED,
                 font=FONT_SMALL).pack(anchor="w")
        self.name_label = tk.Label(cell, text=EMPTY, bg=PANEL, fg=TEXT,
                                   font=("Segoe UI", 13, "bold"))
        self.name_label.pack(anchor="w")

        cell = tk.Frame(body, bg=PANEL)
        cell.grid(row=0, column=1, sticky="w", padx=12, pady=10)
        tk.Label(cell, text="Age", bg=PANEL, fg=MUTED,
                 font=FONT_SMALL).pack(anchor="w")
        self.age_label = tk.Label(cell, text=EMPTY, bg=PANEL, fg=TEXT,
                                  font=("Segoe UI", 13, "bold"))
        self.age_label.pack(anchor="w")

    def build_vitals(self, parent):
        wrap, body = self.make_section(parent, "Vitals (from Whisper)")
        wrap.pack(fill="x", pady=(14, 0))
        body.grid_columnconfigure(0, weight=1, uniform="v")
        body.grid_columnconfigure(1, weight=1, uniform="v")

        self.vital_labels = {}
        for i, name in enumerate(VITAL_NAMES):
            cell = tk.Frame(body, bg=CELL)
            cell.grid(row=i // 2, column=i % 2, sticky="nsew", padx=6, pady=6)
            tk.Label(cell, text=name, bg=CELL, fg=MUTED,
                     font=FONT_SMALL, anchor="w").pack(fill="x", padx=10,
                                                       pady=(8, 0))
            value = tk.Label(cell, text=EMPTY, bg=CELL, fg=TEXT,
                             font=("Segoe UI", 13, "bold"), anchor="w")
            value.pack(fill="x", padx=10, pady=(0, 8))
            self.vital_labels[name] = value

    def build_symptoms(self, parent):
        wrap, body = self.make_section(parent, "Symptoms (from Whisper)")
        wrap.pack(fill="both", expand=True, pady=(14, 0))
        frame, self.symptoms_text = self.make_text_frame(body, height=5)
        frame.pack(fill="both", expand=True, padx=1, pady=1)

    # ----- Reports view -----
    def build_reports_view(self, parent):
        parent.grid_columnconfigure(0, weight=0)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        # Left: list of reports
        left = tk.Frame(parent, bg=BG)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 8))

        header = tk.Frame(left, bg=BG)
        header.pack(fill="x", pady=(0, 4))
        tk.Label(header, text="Previous reports", bg=BG, fg=TEXT,
                 font=FONT_BOLD, anchor="w").pack(side="left")
        self.count_label = tk.Label(header, text="", bg=BG, fg=MUTED,
                                    font=FONT_SMALL)
        self.count_label.pack(side="right")

        list_frame = tk.Frame(left, bg=PANEL, highlightthickness=1,
                              highlightbackground=BORDER)
        list_frame.pack(fill="both", expand=True)
        self.report_list = tk.Listbox(
            list_frame, width=40, bg=PANEL, fg=TEXT, font=FONT_MONO,
            selectbackground=SELECT, selectforeground=TEXT,
            activestyle="none", relief="flat", bd=0, highlightthickness=0,
            exportselection=False)
        scroll = ttk.Scrollbar(list_frame, orient="vertical",
                               command=self.report_list.yview,
                               style="Dark.Vertical.TScrollbar")
        self.report_list.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.report_list.pack(side="left", fill="both", expand=True,
                              padx=4, pady=4)
        self.report_list.bind("<<ListboxSelect>>", self.on_report_select)

        refresh = tk.Button(left, text="Refresh", command=self.refresh_reports,
                            bg=CELL, fg=TEXT, activebackground=CELL,
                            activeforeground=TEXT, font=FONT, relief="flat",
                            bd=0, padx=14, pady=6, cursor="hand2")
        refresh.pack(fill="x", pady=(8, 0))

        # Right: report details
        right = tk.Frame(parent, bg=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        tk.Label(right, text="Report details", bg=BG, fg=TEXT, font=FONT_BOLD,
                 anchor="w").pack(fill="x", pady=(0, 4))
        frame, self.detail_text = self.make_text_frame(right, height=20)
        frame.pack(fill="both", expand=True)

        t = self.detail_text
        t.tag_configure("title", font=("Segoe UI", 18, "bold"), foreground=TEXT)
        t.tag_configure("muted", font=FONT, foreground=MUTED)
        t.tag_configure("heading", font=FONT_BOLD, foreground=BLUE,
                        spacing1=16, spacing3=4)
        t.tag_configure("body", font=FONT_TEXT, foreground=TEXT, spacing3=2)

    # ----- Widget helpers -----
    def make_section(self, parent, title):
        wrap = tk.Frame(parent, bg=BG)
        tk.Label(wrap, text=title, bg=BG, fg=TEXT, font=FONT_BOLD,
                 anchor="w").pack(fill="x", pady=(0, 4))
        body = tk.Frame(wrap, bg=PANEL, highlightthickness=1,
                        highlightbackground=BORDER)
        body.pack(fill="both", expand=True)
        return wrap, body

    def make_button(self, parent, text, color, command):
        return tk.Button(parent, text=text, command=command, bg=color,
                         fg="white", activebackground=color,
                         activeforeground="white", disabledforeground=DISABLED_FG,
                         font=FONT_BOLD, relief="flat", bd=0, padx=26, pady=8,
                         cursor="hand2")

    def make_text_frame(self, parent, height):
        frame = tk.Frame(parent, bg=PANEL, highlightthickness=1,
                         highlightbackground=BORDER)
        text = tk.Text(frame, height=height, wrap="word", bg=PANEL, fg=TEXT,
                       insertbackground=TEXT, selectbackground=SELECT,
                       font=FONT_TEXT, relief="flat", bd=0, padx=10, pady=8,
                       state="disabled")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview,
                               style="Dark.Vertical.TScrollbar")
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        return frame, text

    def set_buttons(self, start, stop):
        self.start_btn.configure(state="normal" if start else "disabled",
                                 bg=GREEN if start else DISABLED)
        self.stop_btn.configure(state="normal" if stop else "disabled",
                                bg=RED if stop else DISABLED)

    def append_text(self, widget, text):
        widget.configure(state="normal")
        widget.insert("end", text + "\n")
        widget.see("end")
        widget.configure(state="disabled")

    def clear_text(self, widget):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.configure(state="disabled")

    # ---------- Patient / vitals / symptoms (filled from Whisper) ----------
    def set_patient(self, name, age):
        self.patient_name = name or ""
        self.patient_age = age or ""
        self.name_label.configure(text=self.patient_name or EMPTY)
        self.age_label.configure(text=self.patient_age or EMPTY)

    def set_vitals(self, vitals):
        """vitals: dict like {"Heart rate": "72 bpm", ...}; missing -> dash."""
        self.vitals = {k: v for k, v in vitals.items() if v}
        for name, label in self.vital_labels.items():
            label.configure(text=self.vitals.get(name, EMPTY))

    def set_symptoms(self, symptoms):
        """symptoms: list of strings."""
        self.symptoms = list(symptoms)
        self.clear_text(self.symptoms_text)
        if not self.symptoms:
            self.append_text(self.symptoms_text, EMPTY)
        for s in self.symptoms:
            self.append_text(self.symptoms_text, f"•  {s}")

    def reset_fields(self):
        self.set_patient("", "")
        self.set_vitals({})
        self.set_symptoms([])

    def apply_extracted(self, info):
        self.set_patient(info.get("name"), info.get("age"))
        self.set_vitals(info.get("vitals") or {})
        self.set_symptoms(info.get("symptoms") or [])

    # ---------- Reports ----------
    def load_reports(self):
        reports = []
        for name in os.listdir(REPORTS_DIR):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(REPORTS_DIR, name), "r",
                          encoding="utf-8") as f:
                    reports.append(json.load(f))
            except (OSError, ValueError):
                continue  # skip unreadable files
        reports.sort(key=lambda r: r.get("started_at", ""), reverse=True)
        return reports

    def refresh_reports(self, select_first=False):
        self.reports = self.load_reports()
        self.report_list.delete(0, "end")
        for r in self.reports:
            line = "{:<8} {:<14.14} {}".format(
                r.get("patient_id", "?"),
                r.get("patient_name") or EMPTY,
                fmt_date(r.get("started_at"), short=True),
            )
            self.report_list.insert("end", line)

        n = len(self.reports)
        self.count_label.configure(text=f"{n} report{'s' if n != 1 else ''}")

        if self.reports and select_first:
            self.report_list.selection_set(0)
            self.show_report(0)
        elif not self.reports:
            self.show_empty_report()

    def on_report_select(self, _event):
        sel = self.report_list.curselection()
        if sel:
            self.show_report(sel[0])

    def show_empty_report(self):
        t = self.detail_text
        t.configure(state="normal")
        t.delete("1.0", "end")
        t.insert("end", "No reports yet.\n", "title")
        t.insert("end", "Record a session and its report will appear here.",
                 "muted")
        t.configure(state="disabled")

    def show_report(self, index):
        r = self.reports[index]
        t = self.detail_text
        t.configure(state="normal")
        t.delete("1.0", "end")

        t.insert("end", f"{r.get('patient_id', '?')}\n", "title")
        t.insert("end", f"{fmt_date(r.get('started_at'))}\n", "muted")

        t.insert("end", "DETAILS\n", "heading")
        t.insert("end", f"Patient name:  {r.get('patient_name') or '—'}\n", "body")
        t.insert("end", f"Age:  {r.get('age') or '—'}\n", "body")
        t.insert("end", f"Duration:  {fmt_time(r.get('duration_seconds', 0))}\n",
                 "body")
        t.insert("end", f"Audio file:  {r.get('audio_file', '—')}\n", "body")

        t.insert("end", "VITALS\n", "heading")
        vitals = r.get("vitals") or {}
        if vitals:
            for name, value in vitals.items():
                t.insert("end", f"{name}:  {value}\n", "body")
        else:
            t.insert("end", "None recorded\n", "muted")

        t.insert("end", "SYMPTOMS\n", "heading")
        symptoms = r.get("symptoms") or []
        if symptoms:
            for s in symptoms:
                t.insert("end", f"•  {s}\n", "body")
        else:
            t.insert("end", "None recorded\n", "muted")

        t.insert("end", "FINAL TRANSCRIPT (FASTER-WHISPER)\n", "heading")
        t.insert("end", (r.get("whisper_text") or "(empty)") + "\n", "body")

        t.insert("end", "LIVE TRANSCRIPT (VOSK)\n", "heading")
        t.insert("end", (r.get("vosk_text") or "(empty)") + "\n", "body")

        t.configure(state="disabled")
        t.see("1.0")

    def save_report(self, report):
        path = report.pop("report_file")
        report["patient_name"] = self.patient_name
        report["age"] = self.patient_age
        report["vitals"] = dict(self.vitals)
        report["symptoms"] = list(self.symptoms)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        except OSError as e:
            self.status.configure(text=f"Could not save report: {e}", fg=RED)
            return
        self.refresh_reports(select_first=True)

    # ---------- Models ----------
    def load_whisper(self):
        """Try GPU first (with a warm-up so missing CUDA DLLs fail here,
        not after the first recording). Fall back to CPU if that fails."""
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        try:
            model = WhisperModel(
                WHISPER_MODEL_NAME, device="cuda", compute_type="float16"
            )
            self.ui_q.put(("status", "Warming up GPU..."))
            segs, _ = model.transcribe(silence, language="en")
            list(segs)  # transcribe is lazy; this forces it to actually run
            return model, "GPU"
        except Exception as e:
            traceback.print_exc()
            self.ui_q.put(("status", f"GPU failed ({e}); loading on CPU..."))
            model = WhisperModel(
                WHISPER_MODEL_NAME, device="cpu", compute_type="int8"
            )
            return model, "CPU"

    def load_models(self):
        try:
            SetLogLevel(-1)

            # Whisper first, then Vosk (avoids native DLL conflicts on Windows)
            print("Loading Whisper...", flush=True)
            self.ui_q.put(("status", "Loading Whisper model..."))
            self.whisper_model, self.whisper_device = self.load_whisper()
            print(f"Whisper loaded on {self.whisper_device}", flush=True)

            self.ui_q.put(("status", "Loading Vosk model..."))
            self.vosk_model = Model(VOSK_MODEL_PATH)
            print("Vosk loaded", flush=True)

            self.ui_q.put(("ready", f"Ready (Whisper on {self.whisper_device})"))
        except Exception as e:
            traceback.print_exc()
            self.ui_q.put(("error", f"Model load failed: {e}"))

    # ---------- Recording ----------
    def audio_callback(self, indata, frames, time_info, status):
        self.audio_q.put(bytes(indata))

    def start(self):
        if self.recording or self.busy:
            return

        self.audio_q = queue.Queue()
        recognizer = KaldiRecognizer(self.vosk_model, SAMPLE_RATE)

        try:
            self.stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=4000,
                device=INPUT_DEVICE,
                dtype="int16",
                channels=1,
                callback=self.audio_callback,
            )
            self.stream.start()
        except Exception as e:
            self.status.configure(text=f"Mic error: {e}", fg=RED)
            return

        # New patient ID for every recording
        patient_id = next_patient_id()
        now = datetime.now()
        stamp = now.strftime("%Y%m%d_%H%M%S")
        meta = {
            "patient_id": patient_id,
            "started_at": now.isoformat(timespec="seconds"),
            "audio_file": os.path.join(RECORDINGS_DIR, f"{patient_id}_{stamp}.wav"),
            "report_file": os.path.join(REPORTS_DIR, f"{patient_id}_{stamp}.json"),
        }

        self.show_view("session")
        self.clear_text(self.vosk_text)
        self.clear_text(self.whisper_text)
        self.live_label.configure(text="")
        self.patient_label.configure(text=patient_id)
        self.file_label.configure(text="Audio file: —")
        self.time_label.configure(text="00:00:00", fg=RED)
        self.reset_fields()

        self.recording = True
        self.busy = True
        self.start_time = time.monotonic()
        self.set_buttons(start=False, stop=True)
        self.status.configure(text="Recording...", fg=RED)
        self.tick()

        threading.Thread(target=self.worker, args=(recognizer, meta),
                         daemon=True).start()

    def stop(self):
        if not self.recording:
            return
        self.recording = False
        self.set_buttons(start=False, stop=False)
        self.status.configure(text="Finishing up...", fg=MUTED)
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass
        self.stream = None
        self.audio_q.put(None)  # tell worker to finish

    def tick(self):
        if self.recording:
            elapsed = time.monotonic() - self.start_time
            self.time_label.configure(text=fmt_time(elapsed))
            self.root.after(200, self.tick)

    # ---------- Worker thread ----------
    def worker(self, recognizer, meta):
        recorded = []
        vosk_lines = []

        # Phase 1: live Vosk transcription
        while True:
            data = self.audio_q.get()
            if data is None:
                break
            recorded.append(data)

            if recognizer.AcceptWaveform(data):
                text = json.loads(recognizer.Result()).get("text", "")
                if text:
                    vosk_lines.append(text)
                    self.ui_q.put(("final", text))
                self.ui_q.put(("partial", ""))
            else:
                partial = json.loads(recognizer.PartialResult()).get("partial", "")
                self.ui_q.put(("partial", partial))

        last = json.loads(recognizer.FinalResult()).get("text", "")
        if last:
            vosk_lines.append(last)
            self.ui_q.put(("final", last))
        self.ui_q.put(("partial", ""))

        if not recorded:
            self.ui_q.put(("ready", "No audio recorded"))
            return

        # Phase 2: save the recording
        try:
            audio = np.frombuffer(b"".join(recorded), dtype=np.int16)
            sf.write(meta["audio_file"], audio, SAMPLE_RATE, subtype="PCM_16")
        except Exception as e:
            self.ui_q.put(("error", f"Could not save audio: {e}"))
            return

        duration = len(audio) / SAMPLE_RATE
        self.ui_q.put(("duration", duration))
        self.ui_q.put(("saved", meta["audio_file"]))

        # Phase 3: faster-whisper on the saved file
        self.ui_q.put(("status", "Transcribing with Whisper..."))
        whisper_error = None
        try:
            segments, _info = self.whisper_model.transcribe(
                meta["audio_file"], language="en", beam_size=5, vad_filter=True,
                initial_prompt=("Patient name, age, heart rate, SpO2, blood "
                                "pressure, respiratory rate, temperature, "
                                "symptoms."),
            )
            whisper_text = " ".join(seg.text.strip() for seg in segments).strip()
            whisper_text = whisper_text or "(no speech detected)"
        except Exception as e:
            traceback.print_exc()
            whisper_error = f"Whisper failed: {e}"
            whisper_text = f"({whisper_error})"

        self.ui_q.put(("whisper", whisper_text))
        if not whisper_error:
            try:
                self.ui_q.put(("extracted", extract_info(whisper_text)))
            except Exception as e:
                self.ui_q.put(("status", f"Extraction failed: {e}"))
        self.ui_q.put(("report", {
            "patient_id": meta["patient_id"],
            "started_at": meta["started_at"],
            "duration_seconds": round(duration, 2),
            "audio_file": meta["audio_file"],
            "whisper_text": whisper_text,
            "vosk_text": "\n".join(vosk_lines),
            "report_file": meta["report_file"],
        }))

        if whisper_error:
            self.ui_q.put(("error", whisper_error))
        else:
            self.ui_q.put(("ready", f"Done. {meta['patient_id']} saved"))

    # ---------- UI event loop ----------
    def poll_ui(self):
        try:
            while True:
                kind, value = self.ui_q.get_nowait()
                if kind == "partial":
                    self.live_label.configure(text=value)
                elif kind == "final":
                    self.append_text(self.vosk_text, value)
                elif kind == "whisper":
                    self.append_text(self.whisper_text, value)
                elif kind == "extracted":
                    self.apply_extracted(value)
                elif kind == "duration":
                    self.time_label.configure(text=fmt_time(value), fg=TEXT)
                elif kind == "saved":
                    self.file_label.configure(text=f"Audio file: {value}")
                elif kind == "report":
                    self.save_report(value)
                elif kind == "status":
                    self.status.configure(text=value, fg=MUTED)
                elif kind == "ready":
                    self.busy = False
                    self.time_label.configure(fg=TEXT)
                    self.set_buttons(start=True, stop=False)
                    self.status.configure(text=value, fg=GREEN)
                elif kind == "error":
                    self.busy = False
                    self.time_label.configure(fg=TEXT)
                    self.set_buttons(start=self.vosk_model is not None, stop=False)
                    self.status.configure(text=value, fg=RED)
        except queue.Empty:
            pass
        self.root.after(50, self.poll_ui)

    def on_close(self):
        self.recording = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()