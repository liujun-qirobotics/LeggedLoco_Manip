# Copyright (c) 2026, liujun-qirobotics.
# SPDX-License-Identifier: Apache-2.0

"""A dependency-free Tk mission workbench; UI actions are queued, never applied to physics."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import threading
import tkinter as tk
from collections import deque
from contextlib import suppress
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk

import numpy as np

from .geometry import nominal_pose, rotation, world_to_mixed, yaw

BG, CARD, INK, MUTED = "#0b1220", "#141f30", "#e8eef5", "#91a3b9"
ACCENT, BORDER, RED, GOLD = "#54dfc3", "#25354b", "#fa7a87", "#e7bd73"


class RoundedCard(tk.Frame):
    """A resizable rounded panel whose children use ordinary Tk geometry managers."""

    def __init__(self, parent, *, padx=16, pady=7):
        super().__init__(parent, bg=parent.cget("bg"), highlightthickness=0)
        self.canvas = tk.Canvas(self, bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.content = tk.Frame(self.canvas, bg=CARD, padx=padx, pady=pady)
        self.window = self.canvas.create_window(0, 0, window=self.content, anchor="nw")
        self.canvas.bind("<Configure>", self._resize)
        self.content.bind("<Configure>", self._requested_size)

    def _requested_size(self, _event):
        self.canvas.configure(width=self.content.winfo_reqwidth() + 20, height=self.content.winfo_reqheight() + 20)

    def _resize(self, event):
        w, h, r = event.width, event.height, 22
        points = (
            1,
            r,
            1,
            1,
            r,
            1,
            w - r,
            1,
            w - 1,
            1,
            w - 1,
            r,
            w - 1,
            h - r,
            w - 1,
            h - 1,
            w - r,
            h - 1,
            r,
            h - 1,
            1,
            h - 1,
            1,
            h - r,
        )
        self.canvas.delete("card_background")
        self.canvas.create_polygon(
            *points, smooth=True, splinesteps=24, fill=CARD, outline=BORDER, tags="card_background"
        )
        self.canvas.tag_lower("card_background")
        self.canvas.coords(self.window, 10, 10)
        self.canvas.itemconfigure(self.window, width=max(1, w - 20), height=max(1, h - 20))


def register_core_times_font():
    """Conda Tk without Xft needs the user font directory on the X11 font path."""
    font_dir = Path.home() / ".local/share/fonts/TimesNewRoman"
    if os.environ.get("DISPLAY") and (font_dir / "fonts.dir").is_file() and shutil.which("xset"):
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["xset", "+fp", str(font_dir)], capture_output=True, timeout=2.0, check=False)


class MissionPanel:
    def __init__(self, cfg):
        self.cfg, self.requests = cfg, deque()
        register_core_times_font()
        self.root = tk.Tk(className="LeggedLocoManip")
        self.root.title("LeggedLoco / Manip  ·  Mission Control")
        self.root.geometry("1420x1000")
        self.root.minsize(1200, 900)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.alive, self.keys, self.automatic = True, set(), False
        self._physical_keys = set()
        self._key_lock = threading.Lock()
        self._focused_window = None
        self._display = None
        self._listener = None
        self.font_family = "Times New Roman"
        for name in tkfont.names(self.root):
            tkfont.nametofont(name, self.root).configure(family=self.font_family)
        self.root.option_add("*Font", (self.font_family, 10))
        self.mode = tk.StringVar(value="manual")
        self.speed_profile = tk.StringVar(value="flat")
        self.speed_values = [tk.StringVar(value=str(v)) for v in cfg["navigation"]["speed_profiles"]["flat"]]
        self.manual_widgets, self.gripper_buttons = [], []
        self.velocity_status = tk.StringVar(value="Command 0.00 / 0.00 / 0.00")
        self.ee_position_status = tk.StringVar(value="EE position: waiting")
        self.ee_rotation_status = tk.StringVar(value="EE orientation: waiting")
        self.velocity_error_status = tk.StringVar(value="Base velocity: waiting")
        self._manual_pose = nominal_pose(cfg["home_pose"], cfg["mount_z_offset"])
        self.selected = tk.StringVar(value="flat")
        self.spawn = tk.StringVar(value=cfg["spawn"])
        self.values = [tk.DoubleVar(value=float(v)) for v in [0.0, 0.0, 0.0, *cfg["home_pose"], 0.0, 0.0, 0.0]]
        self._pose_signature = tuple(v.get() for v in self.values[3:])
        self.status = tk.StringVar(value="STABILIZING")
        self.detail = tk.StringVar(value="Preparing policy and scene")
        self.readouts = {}
        self._last_event = None
        self._style()
        self._build()
        self.root.bind_all("<KeyPress>", self._press, add="+")
        self.root.bind_all("<KeyRelease>", self._release, add="+")
        self.root.bind("<FocusOut>", lambda _: self.root.after_idle(self._focus_check))
        self._start_keyboard_listener()

    def _start_keyboard_listener(self):
        """Capture presses in either our panel or MuJoCo viewer; ignore other apps."""
        try:
            from pynput import keyboard
            from Xlib import display

            self._display = display.Display()

            def on_press(key):
                char = getattr(key, "char", None)
                if char and char.lower() in "wasdqe":
                    with self._key_lock:
                        self._physical_keys.add(char.lower())

            def on_release(key):
                char = getattr(key, "char", None)
                if char:
                    with self._key_lock:
                        self._physical_keys.discard(char.lower())

            self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            self._listener.start()
        except Exception as exc:
            self._display = None
            self.detail.set(f"Keyboard listener unavailable: {exc}; focus the panel")

    def _viewer_keys(self):
        if getattr(self, "_display", None) is None:
            return set()
        try:
            window = self._display.get_input_focus().focus
            while hasattr(window, "id") and window.id:
                title = window.get_wm_name() or ""
                if "MuJoCo" in title or "LeggedLoco" in title or "Mission Control" in title:
                    break
                parent = window.query_tree().parent
                if parent.id == window.id:
                    break
                window = parent
            active = "MuJoCo" in title
            # Panel widgets handle their own keys and text-entry focus.
            if not active:
                return set()
            with self._key_lock:
                return set(self._physical_keys)
        except Exception:
            return set()

    def _style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(self.font_family, 10))
        style.configure("TSpinbox", fieldbackground=BG, foreground=INK, arrowcolor=ACCENT)
        style.configure(
            "TCombobox",
            fieldbackground=CARD,
            background=BORDER,
            foreground=INK,
            arrowcolor=ACCENT,
            bordercolor=BORDER,
            padding=7,
        )
        style.map("TCombobox", fieldbackground=[("readonly", CARD)], foreground=[("readonly", INK)])
        style.configure(
            "Mission.Horizontal.TProgressbar",
            background=ACCENT,
            troughcolor=BORDER,
            borderwidth=0,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
        )
        self.root.option_add("*TCombobox*Listbox.background", CARD)
        self.root.option_add("*TCombobox*Listbox.foreground", INK)
        self.root.option_add("*TCombobox*Listbox.font", (self.font_family, 10))

    def _label(self, parent, text="", *, color=INK, size=11, bold=False, **kw):
        return tk.Label(
            parent,
            text=text,
            fg=color,
            bg=parent.cget("bg"),
            font=("Times New Roman", size, "bold" if bold else "normal"),
            **kw,
        )

    def _button(self, parent, text, command, *, primary=False, danger=False):
        bg = ACCENT if primary else ("#412334" if danger else BORDER)
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=BG if primary else (RED if danger else INK),
            activebackground="#73edd4" if primary else "#344963",
            activeforeground=BG if primary else INK,
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=14,
            pady=10,
            font=("Times New Roman", 10, "bold"),
            highlightthickness=0,
        )

    def _card(self, parent, title, subtitle=""):
        frame = RoundedCard(parent)
        content = frame.content
        self._label(content, title, size=12, bold=True).pack(anchor="w")
        if subtitle:
            self._label(content, subtitle, color=MUTED, size=9).pack(anchor="w", pady=(5, 12))
        # The external card owns layout while callers populate its content.
        content.pack = frame.pack
        return content

    def _build(self):
        top = tk.Frame(self.root, bg=BG, padx=25, pady=18)
        top.pack(fill="x")
        self._label(top, "L / M", color=ACCENT, size=24, bold=True).pack(side="left", padx=(0, 15))
        branding = tk.Frame(top, bg=BG)
        branding.pack(side="left")
        self._label(branding, "MISSION CONTROL", size=17, bold=True).pack(anchor="w")
        self._label(branding, "GO2 + PIPER    /    MULTITASK ROOM", color=MUTED, size=9).pack(anchor="w", pady=(4, 0))
        self._label(top, "WBC  ·  50 Hz", color=ACCENT, size=10, bold=True).pack(side="right")
        mode_box = tk.Frame(top, bg=BG)
        mode_box.pack(side="right", padx=25)
        self._label(mode_box, "CONTROL MODE", color=MUTED, size=9).pack(side="left", padx=(0, 10))
        for label, mode in (("MANUAL", "manual"), ("AUTO", "auto")):
            tk.Radiobutton(
                mode_box,
                text=label,
                variable=self.mode,
                value=mode,
                indicatoron=False,
                command=lambda m=mode: self.requests.append(("mode", m)),
                bg=CARD,
                fg=INK,
                selectcolor="#265448",
                activebackground=BORDER,
                activeforeground=INK,
                relief="flat",
                padx=16,
                pady=10,
                font=(self.font_family, 11, "bold"),
            ).pack(side="left", padx=3)
        strip = tk.Frame(self.root, bg=BG, padx=25)
        strip.pack(fill="x", pady=(0, 16))
        for title in ("BASE / WORLD", "END EFFECTOR / WORLD", "OBJECT / CONTACT", "MISSION / TIME"):
            card = RoundedCard(strip, padx=14, pady=12)
            card.pack(side="left", expand=True, fill="both", padx=(0, 8))
            box = card.content
            self._label(box, title, color=MUTED, size=8, bold=True).pack(anchor="w")
            v = tk.StringVar(value="—")
            self._label(box, textvariable=v, size=11, bold=True).pack(anchor="w", pady=(8, 0))
            self.readouts[title] = v
        main = tk.Frame(self.root, bg=BG, padx=25)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2, minsize=405)
        main.rowconfigure(0, weight=1)
        left, right = tk.Frame(main, bg=BG), tk.Frame(main, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        right.grid(row=0, column=1, sticky="nsew")
        map_card = self._card(left, "THE ROOM", "World view  /  click a route to inspect its waypoints")
        map_card.pack(fill="both", expand=True)
        self.map = tk.Canvas(map_card, bg="#101a29", highlightthickness=0, height=265)
        self.map.pack(fill="both", expand=True)
        self._label(
            map_card, "TEAL  route      WHITE  robot      GOLD  object      GREY  terrain", color=MUTED, size=8
        ).pack(anchor="w", pady=(8, 0))
        task_card = self._card(left, "TASK LIBRARY", "Routes  /  object handling  /  door interaction")
        task_card.pack(fill="x", pady=(14, 0))
        routes = tk.Frame(task_card, bg=CARD)
        routes.pack(fill="x")
        for i, (label, value) in enumerate(
            (
                ("01  Flat", "flat"),
                ("02  Ramp", "ramp"),
                ("03  Door", "door"),
                ("04  Gravel", "gravel"),
                ("05  Transfer", "transfer"),
                ("05-1  Approach", "approach"),
                ("05-2  Pregrasp", "pregrasp"),
                ("05-3  Pick + lift", "pick"),
                ("05-4  Place", "place"),
            )
        ):
            b = tk.Radiobutton(
                routes,
                text=label,
                value=value,
                variable=self.selected,
                indicatoron=False,
                selectcolor="#265448",
                bg=BORDER,
                fg=INK,
                activebackground="#315c53",
                activeforeground=INK,
                font=("Times New Roman", 9),
                relief="flat",
                bd=0,
                padx=8,
                pady=9,
                cursor="hand2",
            )
            b.grid(row=i // 3, column=i % 3, sticky="ew", padx=3, pady=3)
        for i in range(3):
            routes.columnconfigure(i, weight=1)
        row = tk.Frame(task_card, bg=CARD)
        row.pack(fill="x", pady=(12, 0))
        self.run_button = self._button(
            row, "Run selected  →", lambda: self.requests.append(("task", self.selected.get())), primary=True
        )
        self.run_button.pack(side="left")
        self.mission_button = self._button(row, "Full mission", lambda: self.requests.append(("task", "mission")))
        self.mission_button.pack(side="left", padx=8)
        self._button(row, "Stop / take over", self.stop, danger=True).pack(side="right")
        controls = self._card(right, "MANUAL CONTROL", "Focus panel or MuJoCo; hold W/S · A/D · Q/E, release to stop")
        controls.pack(fill="x")
        for i, (label, low, high, unit) in enumerate(
            (
                ("Forward", -self.cfg["manual_velocity_limits"][0], self.cfg["manual_velocity_limits"][0], "m/s"),
                ("Lateral", -self.cfg["manual_velocity_limits"][1], self.cfg["manual_velocity_limits"][1], "m/s"),
                ("Turn", -self.cfg["manual_velocity_limits"][2], self.cfg["manual_velocity_limits"][2], "rad/s"),
                ("EE X · link0", 0.40, 0.75, "m"),
                ("EE Y · link0", -0.35, 0.35, "m"),
                ("EE Z · world", 0.10, 0.80, "m"),
                ("Roll offset", -30.0, 30.0, "deg"),
                ("Pitch offset", -40.0, 40.0, "deg"),
                ("Yaw offset", -30.0, 30.0, "deg"),
            )
        ):
            row = tk.Frame(controls, bg=CARD)
            row.pack(fill="x", pady=0)
            self._label(row, label, color=MUTED, size=9, width=15, anchor="w").pack(side="left")
            scale = tk.Scale(
                row,
                from_=low,
                to=high,
                variable=self.values[i],
                orient="horizontal",
                resolution=0.01 if i < 6 else 1.0,
                showvalue=False,
                width=8,
                sliderlength=18,
                bg=CARD,
                fg=INK,
                troughcolor=BORDER,
                highlightthickness=0,
                bd=0,
                activebackground=ACCENT,
                command=lambda _, idx=i: self._scale_change(idx),
            )
            scale.pack(side="left", fill="x", expand=True)
            self.manual_widgets.append(scale)
            if i < 3:
                scale.bind("<ButtonRelease-1>", lambda _, idx=i: self.values[idx].set(0.0))
            self._label(row, textvariable=self.values[i], color=INK, size=9, width=6, anchor="e").pack(side="left")
            self._label(row, unit, color=MUTED, size=8, width=5).pack(side="left")
        fingers = tk.Frame(controls, bg=CARD)
        fingers.pack(fill="x", pady=(3, 0))
        for label, value in (("Open fingers", "open"), ("Close", "close"), ("Hold", "hold")):
            button = self._button(fingers, label, lambda v=value: self.requests.append(("gripper", v)))
            button.pack(side="left", padx=(0, 5))
            self.gripper_buttons.append(button)
        self._build_speed_profiles(right)
        status = self._card(right, "LIVE STATUS")
        status.pack(fill="both", expand=True, pady=(8, 0))
        self._label(status, textvariable=self.status, color=ACCENT, size=12, bold=True).pack(anchor="w", pady=(3, 1))
        self._label(status, textvariable=self.detail, color=MUTED, size=9, wraplength=360, justify="left").pack(
            anchor="w", pady=(0, 3)
        )
        self._label(status, textvariable=self.velocity_status, color=INK, size=9).pack(anchor="w", pady=(0, 3))
        for variable in (self.ee_position_status, self.ee_rotation_status, self.velocity_error_status):
            self._label(status, textvariable=variable, color=MUTED, size=9, anchor="w").pack(fill="x")
        self.progress = ttk.Progressbar(status, style="Mission.Horizontal.TProgressbar", maximum=1.0)
        self.progress.pack(fill="x")
        self.event_log = tk.Text(
            status,
            bg=CARD,
            fg=MUTED,
            height=2,
            bd=0,
            highlightthickness=0,
            font=("Times New Roman", 8),
            wrap="word",
            state="disabled",
        )
        self.event_log.pack(fill="both", expand=True, pady=(3, 0))
        footer = tk.Frame(self.root, bg=BG, padx=25, pady=15)
        footer.pack(side="bottom", fill="x", before=main)
        self._label(footer, "SCENE RESET", color=MUTED, size=9).pack(side="left", padx=(0, 12))
        ttk.Combobox(footer, textvariable=self.spawn, values=list(self.cfg["spawns"]), state="readonly", width=12).pack(
            side="left"
        )
        self._button(footer, "Reset scene", lambda: self.requests.append(("reset", self.spawn.get()))).pack(
            side="left", padx=10
        )
        self._label(footer, "Sim truth  /  pose feedback  /  independent fingers", color=MUTED, size=9).pack(
            side="right"
        )

    def _build_speed_profiles(self, parent):
        card = self._card(parent, "SPEED PROFILES", "Command caps: Vx / Vy (m/s), yaw (rad/s). Apply affects this run.")
        card.pack(fill="x", pady=(12, 0))
        row = tk.Frame(card, bg=CARD)
        row.pack(fill="x")
        select = ttk.Combobox(
            row,
            textvariable=self.speed_profile,
            values=("manual", "flat", "ramp", "gravel", "carry"),
            state="readonly",
            width=9,
        )
        select.pack(side="left", padx=(0, 8))
        select.bind("<<ComboboxSelected>>", self._load_speed_profile)
        for label, var in zip(("Vx", "Vy", "Yaw"), self.speed_values):
            self._label(row, label, color=MUTED, size=9).pack(side="left", padx=(3, 1))
            ttk.Spinbox(row, textvariable=var, from_=0.01, to=1.0, increment=0.01, width=5).pack(side="left")
        self._button(row, "Apply", self._apply_speed_profile).pack(side="right", padx=(5, 0))

    def _load_speed_profile(self, _=None):
        name = self.speed_profile.get()
        values = (
            self.cfg["manual_velocity_limits"] if name == "manual" else self.cfg["navigation"]["speed_profiles"][name]
        )
        for var, val in zip(self.speed_values, values):
            var.set(f"{val:.2f}")

    def _apply_speed_profile(self):
        try:
            values = [float(var.get()) for var in self.speed_values]
        except ValueError:
            self.detail.set("Speed caps must be numbers")
            return
        self.requests.append(("speed", {"profile": self.speed_profile.get(), "limits": values}))

    def refresh_manual_limits(self):
        for i, limit in enumerate(self.cfg["manual_velocity_limits"]):
            self.manual_widgets[i].configure(from_=-limit, to=limit)
            self.values[i].set(float(np.clip(self.values[i].get(), -limit, limit)))

    def _scale_change(self, index):
        if self.automatic and index >= 0:
            return  # Values never reach the controller until explicit takeover.

    def _press(self, event):
        text_input = isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Spinbox, ttk.Spinbox))
        if event.keysym == "space" and not text_input:
            self.stop()
            return "break"
        key = event.keysym.lower()
        if not self.automatic and not text_input and key in "wasdqe":
            self.keys.add(key)
            return "break"
        return None

    def _release(self, event):
        self.keys.discard(event.keysym.lower())

    def _focus_check(self):
        if self.alive and self.root.focus_get() is None:
            self.keys.clear()
            for var in self.values[:3]:
                var.set(0.0)

    def stop(self):
        self.keys.clear()
        for var in self.values[:3]:
            var.set(0.0)
        self.requests.append(("stop", None))

    def close(self):
        self.alive = False
        self.keys.clear()
        if self._listener:
            self._listener.stop()
        if self._display:
            self._display.close()
        self.root.destroy()

    def manual_command(self, state):
        velocity = np.array([v.get() for v in self.values[:3]])
        keys = self.keys | self._viewer_keys()
        caps = np.asarray(self.cfg["manual_velocity_limits"])
        if keys:
            velocity = caps * np.array(
                [("w" in keys) - ("s" in keys), ("a" in keys) - ("d" in keys), ("q" in keys) - ("e" in keys)]
            )
        signature = tuple(v.get() for v in self.values[3:])
        if signature != self._pose_signature:
            self._manual_pose = nominal_pose(signature[:3], self.cfg["mount_z_offset"], np.radians(signature[3:]))
            self._pose_signature = signature
        return np.r_[np.clip(velocity, -caps, caps), self._manual_pose]

    def sync_manual(self, command, link_height):
        from .geometry import rotation

        for var, val in zip(self.values[:6], command[:6]):
            var.set(round(float(val), 3))
        nominal = rotation(nominal_pose(command[3:6], self.cfg["mount_z_offset"])[3:]).as_euler("xyz")
        actual = rotation(command[6:10]).as_euler("xyz")
        for var, val in zip(self.values[6:], np.degrees(actual - nominal)):
            var.set(round(float(val), 1))
        self._manual_pose = command[3:].copy()
        self._pose_signature = tuple(v.get() for v in self.values[3:])

    def pump(self):
        if self.alive:
            try:
                self.root.update_idletasks()
                self.root.update()
            except tk.TclError:
                self.alive = False

    def update(self, state, planner, sim_time, ready, command, mode="manual"):
        self.automatic = mode == "auto"
        self.mode.set(mode)
        for widget in self.manual_widgets + self.gripper_buttons:
            widget.configure(state="normal" if ready and not self.automatic else "disabled")
        for widget in (self.run_button, self.mission_button):
            widget.configure(state="normal" if ready and self.automatic and not planner.active else "disabled")
        self.velocity_status.set(
            f"Command: {command[0]:+.2f} / {command[1]:+.2f} / {command[2]:+.2f}"
            f"   |   actual speed: {np.linalg.norm(state.linear_velocity[:2]):.2f} m/s"
        )
        actual = world_to_mixed(state.ee_position, state.ee_quaternion, state.link_position, state.link_quaternion)

        def fmt(values):
            return " / ".join(f"{v:+.2f}" for v in values)

        target_rpy = rotation(command[6:10]).as_euler("xyz", degrees=True)
        actual_rpy = rotation(actual[3:]).as_euler("xyz", degrees=True)
        delta_rpy = (target_rpy - actual_rpy + 180.0) % 360.0 - 180.0
        body_rot = rotation(state.base_quaternion)
        actual_vel = np.r_[
            body_rot.inv().apply(state.linear_velocity)[:2], body_rot.inv().apply(state.angular_velocity)[2]
        ]
        self.ee_position_status.set(
            f"EE XYZ  cmd {fmt(command[3:6])}  actual {fmt(actual[:3])}  err {fmt(command[3:6] - actual[:3])} m"
        )
        self.ee_rotation_status.set(
            f"EE RPY  cmd {fmt(target_rpy)}  actual {fmt(actual_rpy)}  err {fmt(delta_rpy)} deg"
        )
        self.velocity_error_status.set(
            f"Base Vx/Vy/Yaw  cmd {fmt(command[:3])}  actual {fmt(actual_vel)}  err {fmt(command[:3] - actual_vel)}"
        )
        self.status.set(planner.phase if ready else "STABILIZING")
        self.detail.set(planner.message if ready else "Preparing WBC policy; controls become active shortly")
        self.progress["value"] = planner.progress
        x, y = state.base_position[:2]
        self.readouts["BASE / WORLD"].set(f"{x:+.2f}, {y:+.2f} m  /  {math.degrees(yaw(state.base_quaternion)):+.0f}°")
        p = state.ee_position
        self.readouts["END EFFECTOR / WORLD"].set(f"{p[0]:+.2f}  {p[1]:+.2f}  {p[2]:.2f} m")
        c = "".join("●" if v else "○" for v in state.contacts)
        self.readouts["OBJECT / CONTACT"].set(
            f"Z {state.object_position[2]:.3f} m   {c}" + ("  CARRY" if planner.carrying else "")
        )
        error = f"{planner.position_error:.3f} m" if planner.position_error is not None else "—"
        self.readouts["MISSION / TIME"].set(f"{sim_time:6.1f} s   /   error {error}")
        if planner.events and planner.events[-1] != self._last_event:
            self._last_event = planner.events[-1]
            self.event_log.configure(state="normal")
            self.event_log.insert("end", f"{sim_time:6.1f}  {self._last_event}\n")
            self.event_log.see("end")
            self.event_log.configure(state="disabled")
        self._draw_map(state)

    def _draw_map(self, state):
        canvas = self.map
        w, h = max(canvas.winfo_width(), 400), max(canvas.winfo_height(), 200)
        canvas.delete("all")
        scale = min((w - 35) / 15.0, (h - 30) / 10.0)
        ox, oy = (w - 15 * scale) / 2, (h - 10 * scale) / 2

        def point(x, y):
            return ox + (x + 2) * scale, oy + (5 - y) * scale

        def box(x1, y1, x2, y2, color, outline=BORDER):
            canvas.create_rectangle(*point(x1, y1), *point(x2, y2), fill=color, outline=outline)

        box(-2, -5, 13, 5, "#101a29")
        for x in range(-1, 13):
            canvas.create_line(*point(x, -5), *point(x, 5), fill="#1a283b")
        for y in range(-4, 5):
            canvas.create_line(*point(-2, y), *point(13, y), fill="#1a283b")
        box(1.5, -3.2, 5.5, -1.2, "#35404e")
        box(10.4, -0.35, 12.4, 2.15, "#4b4437")
        for x, y, label in ((3.5, -2.2, "RAMP"), (11.4, 0.9, "GRAVEL"), (11.4, 4.0, "PICK"), (0.0, 3.5, "PLACE")):
            canvas.create_text(*point(x, y), text=label, fill=MUTED, font=("Times New Roman", 8))
        hinge = np.array([8.8, -2.9])
        a = state.door_angle
        end = hinge + np.array([-1.4 * np.sin(a), 1.4 * np.cos(a)])
        canvas.create_line(*point(*hinge), *point(*end), fill=GOLD, width=3)
        route = self.cfg["routes"].get(self.selected.get(), [])
        if route:
            points = [point(p["x"], p["y"]) for p in route]
            if len(points) > 1:
                canvas.create_line(*[v for p in points for v in p], fill=ACCENT, width=2, dash=(4, 3))
            for x, y in points:
                canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=ACCENT, outline="")
        x, y = point(*state.object_position[:2])
        canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=GOLD, outline="")
        x, y = point(*state.base_position[:2])
        a = yaw(state.base_quaternion)
        coords = []
        for dx, dy in ((0.25, 0), (-0.18, 0.14), (-0.10, 0), (-0.18, -0.14)):
            coords.extend(
                (x + (np.cos(a) * dx - np.sin(a) * dy) * scale, y - (np.sin(a) * dx + np.cos(a) * dy) * scale)
            )
        canvas.create_polygon(coords, fill=INK, outline=ACCENT, width=2)
