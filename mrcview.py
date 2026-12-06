#!/usr/bin/env python3
"""
mrcview.py - a small 3dmod-style viewer for MRC volumes that works over
SSH X11 forwarding WITHOUT OpenGL.

Why: 3dmod draws with OpenGL. Over `ssh -X/-Y` that needs *indirect GLX* on
the Mac's X server, which is broken in XQuartz on macOS Tahoe. This viewer
uses only Tk, i.e. plain core-X11 image drawing (XPutImage), which XQuartz
still handles fine. All slicing/resampling is done with numpy on the remote
machine; only the on-screen pixels travel over the SSH link.

Views
  Zap     one section at a time, zoom, pan, section slider
  XYZ     XY / XZ / YZ orthogonal planes linked by a shared cursor
  Slicer  arbitrary oblique plane (X/Y/Z rotation) with slab thickness

Usage (on the remote Linux machine, after `ssh -Y -C user@host`):
    python3 mrcview.py volume.mrc            # opens the Zap view
    python3 mrcview.py volume.mrc --xyz --slicer

Requires: Python 3 with tkinter, numpy, mrcfile (pip install --user mrcfile).
Optional: scipy (trilinear interpolation in the Slicer; nearest otherwise).

Coordinates shown in the UI are 1-based, like IMOD.
"""
import argparse
import math
import os
import sys

import numpy as np
import tkinter as tk
from tkinter import ttk

try:
    import mrcfile
except ImportError:
    sys.exit("mrcview: needs the 'mrcfile' package:  pip install --user mrcfile")

try:
    from scipy.ndimage import map_coordinates
except ImportError:
    map_coordinates = None

OUTSIDE = 28          # gray level drawn outside the volume
CURSOR = "#ff4040"    # cursor colour
CROSS = "#e6c619"     # XYZ crosshair colour


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def to_photo(gray):
    """uint8 2-D array -> Tk PhotoImage via an in-memory binary PGM.
    Needs no Pillow; Tk sends it to the X server as a plain XImage."""
    h, w = gray.shape
    header = b"P5\n%d %d\n255\n" % (w, h)
    return tk.PhotoImage(data=header + np.ascontiguousarray(gray).tobytes(),
                         format="PPM")


def sample_plane(plane, cx, cy, zoom, W, H):
    """Nearest-neighbour sample a 2-D array (rows=v, cols=u) for a WxH
    display centred on continuous image coords (cx, cy); v increases upward.
    Only the voxels that are actually displayed are read, so this is cheap
    even on huge memory-mapped files."""
    nv, nu = plane.shape
    u = np.floor(cx + (np.arange(W) + 0.5 - W / 2) / zoom).astype(np.int64)
    v = np.floor(cy - (np.arange(H) + 0.5 - H / 2) / zoom).astype(np.int64)
    oku = (u >= 0) & (u < nu)
    okv = (v >= 0) & (v < nv)
    out = np.full((H, W), np.nan, np.float32)
    if oku.any() and okv.any():
        out[np.ix_(okv, oku)] = np.asarray(plane[np.ix_(v[okv], u[oku])],
                                           dtype=np.float32)
    return out


def rotation(ax, ay, az):
    """Rotation matrix (acting on x,y,z column vectors), X applied first."""
    ax, ay, az = map(math.radians, (ax, ay, az))
    cx, sx, cy, sy, cz, sz = (math.cos(ax), math.sin(ax), math.cos(ay),
                              math.sin(ay), math.cos(az), math.sin(az))
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def bind_wheel(widget, fn):
    """fn(step, event) with step = +1 / -1. XQuartz delivers trackpad and
    mouse-wheel scrolling as X buttons 4/5."""
    widget.bind("<Button-4>", lambda e: fn(+1, e))
    widget.bind("<Button-5>", lambda e: fn(-1, e))
    widget.bind("<MouseWheel>", lambda e: fn(+1 if e.delta > 0 else -1, e))


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
class Volume:
    def __init__(self, path):
        self.path = path
        self.mrc = mrcfile.mmap(path, mode="r", permissive=True)
        d = self.mrc.data
        if d is None:
            raise ValueError("could not read data from %s" % path)
        if d.ndim == 2:
            d = d[np.newaxis]
        elif d.ndim != 3:
            raise ValueError("unsupported data shape %s" % (d.shape,))
        if np.iscomplexobj(d):
            d = np.abs(d)
        self.data = d
        self.nz, self.ny, self.nx = d.shape
        self.mode = int(self.mrc.header.mode)
        self.apix = float(self.mrc.voxel_size.x)

        # robust intensity statistics from a subsample (headers are often wrong)
        zs = np.unique(np.linspace(0, self.nz - 1, min(self.nz, 9)).astype(int))
        step = max(1, int(math.sqrt(self.ny * self.nx / 250000)))
        s = np.concatenate([np.asarray(d[z, ::step, ::step], np.float32).ravel()
                            for z in zs])
        s = s[np.isfinite(s)]
        self.dmin, self.dmax = float(s.min()), float(s.max())
        if self.dmax <= self.dmin:
            self.dmax = self.dmin + 1.0
        self.lo, self.hi = (float(p) for p in np.percentile(s, [0.5, 99.5]))
        self.mean, self.std = float(s.mean()), float(s.std())

    def value(self, x, y, z):
        if 0 <= x < self.nx and 0 <= y < self.ny and 0 <= z < self.nz:
            return float(self.data[z, y, x])
        return None


# --------------------------------------------------------------------------
# main / info window (shared state: cursor + contrast)
# --------------------------------------------------------------------------
class App:
    def __init__(self, root, vol):
        self.root, self.vol = root, vol
        self.cur = [vol.nx // 2, vol.ny // 2, vol.nz // 2]
        self.views = []
        self._dirty = set()
        self._pending = False
        self._sync = False

        root.title("mrcview - " + os.path.basename(vol.path))
        f = ttk.Frame(root, padding=8)
        f.pack(fill="both", expand=True)

        mode_names = {0: "int8", 1: "int16", 2: "float32", 4: "complex64",
                      6: "uint16", 12: "float16"}
        info = ("%s\n%d x %d x %d   mode %d (%s)   pixel %.3f Å\n"
                "sampled range %.4g .. %.4g   mean %.4g  sd %.4g") % (
            os.path.basename(vol.path), vol.nx, vol.ny, vol.nz, vol.mode,
            mode_names.get(vol.mode, "?"), vol.apix, vol.dmin, vol.dmax,
            vol.mean, vol.std)
        ttk.Label(f, text=info, justify="left").grid(row=0, column=0,
                                                     columnspan=6, sticky="w")

        # cursor
        cf = ttk.LabelFrame(f, text="Current point (1-based)", padding=4)
        cf.grid(row=1, column=0, columnspan=6, sticky="ew", pady=6)
        self.cvars = []
        for i, (name, n) in enumerate(zip("XYZ", (vol.nx, vol.ny, vol.nz))):
            ttk.Label(cf, text=name).pack(side="left", padx=(6 if i else 0, 2))
            var = tk.StringVar()
            sb = tk.Spinbox(cf, from_=1, to=n, width=6, textvariable=var,
                            command=lambda i=i: self._from_spin(i))
            sb.bind("<Return>", lambda e, i=i: self._from_spin(i))
            sb.pack(side="left")
            self.cvars.append(var)
        self.valvar = tk.StringVar()
        ttk.Label(cf, textvariable=self.valvar).pack(side="left", padx=10)

        # contrast, 0-255 levels across the sampled range, like 3dmod
        self.black = tk.DoubleVar(value=self._level(vol.lo))
        self.white = tk.DoubleVar(value=self._level(vol.hi))
        self.invert = tk.BooleanVar(value=False)
        for r, (lab, var) in enumerate((("Black", self.black),
                                        ("White", self.white)), start=2):
            ttk.Label(f, text=lab).grid(row=r, column=0, sticky="w")
            tk.Scale(f, from_=0, to=255, orient="horizontal", variable=var,
                     showvalue=True, length=260,
                     command=lambda _v: self.changed()).grid(
                row=r, column=1, columnspan=5, sticky="ew")
        bf = ttk.Frame(f)
        bf.grid(row=4, column=0, columnspan=6, sticky="w", pady=(4, 0))
        ttk.Checkbutton(bf, text="Invert", variable=self.invert,
                        command=self.changed).pack(side="left")
        ttk.Button(bf, text="Auto contrast", command=self.auto).pack(
            side="left", padx=6)

        vf = ttk.Frame(f)
        vf.grid(row=5, column=0, columnspan=6, sticky="w", pady=(8, 0))
        ttk.Button(vf, text="Zap", command=lambda: ZapView(self)).pack(side="left")
        ttk.Button(vf, text="XYZ", command=lambda: XYZView(self)).pack(
            side="left", padx=6)
        ttk.Button(vf, text="Slicer", command=lambda: SlicerView(self)).pack(
            side="left")
        ttk.Button(vf, text="Quit", command=root.destroy).pack(side="left",
                                                                padx=(18, 0))
        f.columnconfigure(1, weight=1)
        self._update_cursor_widgets()

    # --- contrast -------------------------------------------------------
    def _level(self, value):
        v = self.vol
        return round(255 * (value - v.dmin) / (v.dmax - v.dmin))

    def _value(self, level):
        v = self.vol
        return v.dmin + level / 255.0 * (v.dmax - v.dmin)

    def auto(self):
        self.black.set(self._level(self.vol.lo))
        self.white.set(self._level(self.vol.hi))
        self.changed()

    def to_gray(self, a):
        lo, hi = self._value(self.black.get()), self._value(self.white.get())
        if hi == lo:
            hi = lo + 1e-6 * (abs(lo) + 1)
        g = (a - lo) * (255.0 / (hi - lo))   # black > white inverts, like 3dmod
        bad = ~np.isfinite(g)
        g = np.clip(np.nan_to_num(g), 0, 255).astype(np.uint8)
        if self.invert.get():
            g = 255 - g
        g[bad] = OUTSIDE
        return g

    # --- cursor ---------------------------------------------------------
    def set_cursor(self, x=None, y=None, z=None):
        v = self.vol
        for i, (val, n) in enumerate(zip((x, y, z), (v.nx, v.ny, v.nz))):
            if val is not None:
                self.cur[i] = int(min(max(int(round(val)), 0), n - 1))
        self.changed()

    def _from_spin(self, i):
        if self._sync:
            return
        try:
            val = int(float(self.cvars[i].get())) - 1
        except ValueError:
            return
        self.set_cursor(**{"xyz"[i]: val})

    def _update_cursor_widgets(self):
        self._sync = True
        for var, c in zip(self.cvars, self.cur):
            var.set(str(c + 1))
        self._sync = False
        val = self.vol.value(*self.cur)
        self.valvar.set("value %.5g" % val if val is not None else "")

    # --- redraw scheduling: coalesce bursts of events into one redraw ----
    def changed(self, view=None):
        self._dirty.update([view] if view else self.views)
        if not self._pending:
            self._pending = True
            self.root.after_idle(self._flush)

    def _flush(self):
        self._pending = False
        dirty, self._dirty = self._dirty, set()
        self._update_cursor_widgets()
        for view in list(dirty):
            if view in self.views:
                view.redraw()


# --------------------------------------------------------------------------
# views
# --------------------------------------------------------------------------
class BaseView:
    def __init__(self, app, title, w=640, h=640):
        self.app, self.vol = app, app.vol
        self.win = tk.Toplevel(app.root)
        self.win.title(title)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(self.win, width=w, height=h, bg="#111111",
                                highlightthickness=0, cursor="crosshair")
        self.status = tk.StringVar()
        self.photos = []
        app.views.append(self)

    def finish_layout(self):
        self.canvas.pack(fill="both", expand=True)
        ttk.Label(self.win, textvariable=self.status, anchor="w").pack(
            fill="x", side="bottom")
        self.canvas.bind("<Configure>", lambda e: self.app.changed(self))
        self.win.bind("<Escape>", lambda e: self.close())
        self.app.changed(self)

    def size(self):
        return self.canvas.winfo_width(), self.canvas.winfo_height()

    def close(self):
        if self in self.app.views:
            self.app.views.remove(self)
        self.win.destroy()

    def show_value(self, x, y, z):
        val = self.vol.value(x, y, z)
        self.status.set("x %d  y %d  z %d   value %.5g" % (x + 1, y + 1, z + 1, val)
                        if val is not None else "")


class ZapView(BaseView):
    """Single section. Left-click: set current point. Left-drag: pan.
    Wheel / Up / Down / PgUp / PgDn: change section. +/-: zoom. f/Home: fit."""

    def __init__(self, app):
        super().__init__(app, "Zap")
        v = self.vol
        bar = ttk.Frame(self.win, padding=2)
        bar.pack(fill="x", side="top")
        ttk.Button(bar, text="−", width=3,
                   command=lambda: self.zoom_by(1 / 1.25)).pack(side="left")
        ttk.Button(bar, text="+", width=3,
                   command=lambda: self.zoom_by(1.25)).pack(side="left")
        ttk.Button(bar, text="Fit", width=4, command=self.fit).pack(side="left")
        self.zoomvar = tk.StringVar()
        ttk.Label(bar, textvariable=self.zoomvar, width=9).pack(side="left", padx=4)
        ttk.Label(bar, text="Z").pack(side="left")
        self.zvar = tk.IntVar(value=app.cur[2] + 1)
        self._sync = False
        tk.Scale(bar, from_=1, to=max(v.nz, 1), orient="horizontal",
                 variable=self.zvar, showvalue=True,
                 command=self._on_zscale).pack(side="left", fill="x", expand=True)
        self.zoom = None
        self.cx, self.cy = v.nx / 2, v.ny / 2
        self._press = None

        c = self.canvas
        c.bind("<ButtonPress-1>", self._on_press)
        c.bind("<B1-Motion>", self._on_drag)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<Motion>", self._on_motion)
        bind_wheel(c, lambda s, e: self.step_z(s))
        w = self.win
        for k in ("<Up>", "<Prior>"):
            w.bind(k, lambda e: self.step_z(+1))
        for k in ("<Down>", "<Next>"):
            w.bind(k, lambda e: self.step_z(-1))
        for k in ("<plus>", "<equal>", "<KP_Add>"):
            w.bind(k, lambda e: self.zoom_by(1.25))
        for k in ("<minus>", "<KP_Subtract>"):
            w.bind(k, lambda e: self.zoom_by(1 / 1.25))
        for k in ("<f>", "<Home>"):
            w.bind(k, lambda e: self.fit())
        self.finish_layout()

    # coordinate transforms (image coords are continuous, y up)
    def s2i(self, sx, sy):
        W, H = self.size()
        return (self.cx + (sx - W / 2) / self.zoom,
                self.cy - (sy - H / 2) / self.zoom)

    def i2s(self, u, v):
        W, H = self.size()
        return W / 2 + (u - self.cx) * self.zoom, H / 2 - (v - self.cy) * self.zoom

    def fit(self):
        W, H = self.size()
        self.zoom = 0.95 * min(W / self.vol.nx, H / self.vol.ny)
        self.cx, self.cy = self.vol.nx / 2, self.vol.ny / 2
        self.app.changed(self)

    def zoom_by(self, f):
        self.zoom = min(max(self.zoom * f, 0.01), 64)
        self.app.changed(self)

    def step_z(self, s):
        self.app.set_cursor(z=self.app.cur[2] + s)

    def _on_zscale(self, _val):
        if not self._sync:
            self.app.set_cursor(z=self.zvar.get() - 1)

    def _on_press(self, e):
        self._press = (e.x, e.y, self.cx, self.cy, False)
        self.win.focus_set()

    def _on_drag(self, e):
        if not self._press:
            return
        x0, y0, cx0, cy0, moved = self._press
        dx, dy = e.x - x0, e.y - y0
        if moved or abs(dx) + abs(dy) > 3:
            self._press = (x0, y0, cx0, cy0, True)
            self.cx, self.cy = cx0 - dx / self.zoom, cy0 + dy / self.zoom
            self.app.changed(self)

    def _on_release(self, e):
        if self._press and not self._press[4]:
            u, v = self.s2i(e.x, e.y)
            self.app.set_cursor(x=math.floor(u), y=math.floor(v))
        self._press = None

    def _on_motion(self, e):
        if self.zoom:
            u, v = self.s2i(e.x, e.y)
            self.show_value(math.floor(u), math.floor(v), self.app.cur[2])

    def redraw(self):
        W, H = self.size()
        if W < 4 or H < 4:
            return
        if self.zoom is None:
            self.zoom = 0.95 * min(W / self.vol.nx, H / self.vol.ny)
        x, y, z = self.app.cur
        a = sample_plane(self.vol.data[z], self.cx, self.cy, self.zoom, W, H)
        photo = to_photo(self.app.to_gray(a))
        c = self.canvas
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=photo)
        self.photos = [photo]
        sx, sy = self.i2s(x + 0.5, y + 0.5)
        r = max(6, self.zoom / 2 + 4)
        c.create_line(sx - r, sy, sx - 2, sy, fill=CURSOR)
        c.create_line(sx + 2, sy, sx + r, sy, fill=CURSOR)
        c.create_line(sx, sy - r, sx, sy - 2, fill=CURSOR)
        c.create_line(sx, sy + 2, sx, sy + r, fill=CURSOR)
        self._sync = True
        self.zvar.set(z + 1)
        self._sync = False
        self.zoomvar.set("zoom %.2f" % self.zoom)
        self.win.title("Zap  -  Z %d / %d" % (z + 1, self.vol.nz))


class XYZView(BaseView):
    """XY (lower left), XZ (above, Z up), YZ (right, Z to the right).
    Click/drag in a panel to move the current point; wheel over a panel
    steps through the perpendicular axis."""
    G = 6

    def __init__(self, app):
        super().__init__(app, "XYZ", 760, 760)
        c = self.canvas
        c.bind("<ButtonPress-1>", self._on_click)
        c.bind("<B1-Motion>", self._on_click)
        c.bind("<Motion>", self._on_motion)
        bind_wheel(c, self._on_wheel)
        self.panels = {}
        self.finish_layout()

    def _layout(self, W, H):
        v, g = self.vol, self.G
        zoom = max(1e-3, min((W - 3 * g) / (v.nx + v.nz),
                             (H - 3 * g) / (v.ny + v.nz)))
        wx, hy, dz = v.nx * zoom, v.ny * zoom, v.nz * zoom
        self.zoom = zoom
        # name: (left, top, width, height)
        self.panels = {"xz": (g, g, wx, dz),
                       "xy": (g, 2 * g + dz, wx, hy),
                       "yz": (2 * g + wx, 2 * g + dz, dz, hy)}

    def _hit(self, sx, sy):
        for name, (l, t, w, h) in self.panels.items():
            if l <= sx < l + w and t <= sy < t + h:
                return name, (sx - l) / self.zoom, (t + h - sy) / self.zoom
        return None, None, None

    def _to_xyz(self, name, u, v):
        x, y, z = self.app.cur
        if name == "xy":
            return math.floor(u), math.floor(v), z
        if name == "xz":
            return math.floor(u), y, math.floor(v)
        return x, math.floor(v), math.floor(u)        # yz: u = z, v = y

    def _on_click(self, e):
        name, u, v = self._hit(e.x, e.y)
        if name:
            self.app.set_cursor(*self._to_xyz(name, u, v))

    def _on_motion(self, e):
        name, u, v = self._hit(e.x, e.y)
        if name:
            self.show_value(*self._to_xyz(name, u, v))

    def _on_wheel(self, s, e):
        name, _, _ = self._hit(e.x, e.y)
        x, y, z = self.app.cur
        if name == "xy":
            self.app.set_cursor(z=z + s)
        elif name == "xz":
            self.app.set_cursor(y=y + s)
        elif name == "yz":
            self.app.set_cursor(x=x + s)

    def redraw(self):
        W, H = self.size()
        if W < 20 or H < 20:
            return
        self._layout(W, H)
        v, d = self.vol, self.vol.data
        x, y, z = self.app.cur
        planes = {"xy": d[z],               # rows y, cols x
                  "xz": d[:, y, :],         # rows z, cols x
                  "yz": d[:, :, x].T}       # rows y, cols z
        c = self.canvas
        c.delete("all")
        self.photos = []
        for name, plane in planes.items():
            l, t, w, h = self.panels[name]
            iw, ih = max(1, int(round(w))), max(1, int(round(h)))
            nv, nu = plane.shape
            a = sample_plane(plane, nu / 2, nv / 2, self.zoom, iw, ih)
            p = to_photo(self.app.to_gray(a))
            c.create_image(l, t, anchor="nw", image=p)
            self.photos.append(p)
        zm = self.zoom

        def hline(name, val):
            l, t, w, h = self.panels[name]
            yy = t + h - (val + 0.5) * zm
            c.create_line(l, yy, l + w, yy, fill=CROSS)

        def vline(name, val):
            l, t, w, h = self.panels[name]
            xx = l + (val + 0.5) * zm
            c.create_line(xx, t, xx, t + h, fill=CROSS)

        vline("xy", x); hline("xy", y)
        vline("xz", x); hline("xz", z)
        vline("yz", z); hline("yz", y)
        for name, lab in (("xy", "XY  z=%d" % (z + 1)),
                          ("xz", "XZ  y=%d" % (y + 1)),
                          ("yz", "YZ  x=%d" % (x + 1))):
            l, t, _, _ = self.panels[name]
            c.create_text(l + 4, t + 3, anchor="nw", text=lab, fill=CROSS)


class SlicerView(BaseView):
    """Oblique plane through the current point. Sliders rotate about X, Y, Z;
    thickness averages a slab. Left-click: recentre on that point.
    Left-drag: slide the plane sideways. Wheel: move along the plane normal."""

    def __init__(self, app):
        super().__init__(app, "Slicer")
        ctl = ttk.Frame(self.win, padding=2)
        ctl.pack(fill="x", side="top")
        self.ang = []
        for i, name in enumerate("XYZ"):
            var = tk.DoubleVar(value=0.0)
            tk.Scale(ctl, from_=-180, to=180, resolution=0.5, orient="horizontal",
                     label="%s rotation" % name, variable=var,
                     command=lambda _v: self.app.changed(self)).grid(
                row=0, column=i, sticky="ew", padx=2)
            ctl.columnconfigure(i, weight=1)
            self.ang.append(var)
        row = ttk.Frame(ctl)
        row.grid(row=1, column=0, columnspan=3, sticky="ew")
        self.thick = tk.IntVar(value=1)
        ttk.Label(row, text="Thickness").pack(side="left")
        tk.Spinbox(row, from_=1, to=200, width=4, textvariable=self.thick,
                   command=lambda: self.app.changed(self)).pack(side="left")
        self.interp = tk.BooleanVar(value=map_coordinates is not None)
        cb = ttk.Checkbutton(row, text="Interpolate", variable=self.interp,
                             command=lambda: self.app.changed(self))
        cb.pack(side="left", padx=6)
        if map_coordinates is None:
            cb.state(["disabled"])
        ttk.Button(row, text="−", width=3,
                   command=lambda: self.zoom_by(1 / 1.25)).pack(side="left")
        ttk.Button(row, text="+", width=3,
                   command=lambda: self.zoom_by(1.25)).pack(side="left")
        ttk.Button(row, text="Reset", command=self.reset).pack(side="left", padx=6)
        self.zoom = None
        self._press = None
        c = self.canvas
        c.bind("<ButtonPress-1>", self._on_press)
        c.bind("<B1-Motion>", self._on_drag)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<Motion>", self._on_motion)
        bind_wheel(c, self._on_wheel)
        for k in ("<plus>", "<equal>", "<KP_Add>"):
            self.win.bind(k, lambda e: self.zoom_by(1.25))
        for k in ("<minus>", "<KP_Subtract>"):
            self.win.bind(k, lambda e: self.zoom_by(1 / 1.25))
        self.finish_layout()

    def basis(self):
        r = rotation(*(a.get() for a in self.ang))
        return r[:, 0], r[:, 1], r[:, 2]          # e1 (screen right), e2 (up), normal

    def reset(self):
        for a in self.ang:
            a.set(0.0)
        self.zoom = None
        self.app.changed(self)

    def zoom_by(self, f):
        if self.zoom:
            self.zoom = min(max(self.zoom * f, 0.01), 64)
            self.app.changed(self)

    def _plane_point(self, sx, sy, t=0.0):
        W, H = self.size()
        e1, e2, n = self.basis()
        a, b = (sx - W / 2) / self.zoom, -(sy - H / 2) / self.zoom
        return np.array(self.app.cur, float) + a * e1 + b * e2 + t * n

    def _on_press(self, e):
        self._press = (e.x, e.y, list(self.app.cur), False)
        self.win.focus_set()

    def _on_drag(self, e):
        if not self._press:
            return
        x0, y0, c0, moved = self._press
        dx, dy = e.x - x0, e.y - y0
        if moved or abs(dx) + abs(dy) > 3:
            self._press = (x0, y0, c0, True)
            e1, e2, _ = self.basis()
            p = np.array(c0, float) - (dx * e1 - dy * e2) / self.zoom
            self.app.set_cursor(*p)

    def _on_release(self, e):
        if self._press and not self._press[3]:
            self.app.set_cursor(*self._plane_point(e.x, e.y))
        self._press = None

    def _on_motion(self, e):
        if self.zoom:
            p = np.rint(self._plane_point(e.x, e.y)).astype(int)
            self.show_value(*p)

    def _on_wheel(self, s, e):
        _, _, n = self.basis()
        self.app.set_cursor(*(np.array(self.app.cur, float) + s * n))

    def _sample(self, P):
        x, y, z = P
        d = self.vol.data
        if self.interp.get() and map_coordinates is not None:
            return map_coordinates(d, [z, y, x], order=1, mode="constant",
                                   cval=np.nan, output=np.float32, prefilter=False)
        ix, iy, iz = (np.rint(q).astype(np.int64) for q in (x, y, z))
        ok = ((ix >= 0) & (ix < self.vol.nx) & (iy >= 0) & (iy < self.vol.ny)
              & (iz >= 0) & (iz < self.vol.nz))
        out = np.full(x.shape, np.nan, np.float32)
        out[ok] = d[iz[ok], iy[ok], ix[ok]]
        return out

    def redraw(self):
        W, H = self.size()
        if W < 4 or H < 4:
            return
        v = self.vol
        if self.zoom is None:
            self.zoom = 0.95 * min(W, H) / max(v.nx, v.ny, v.nz)
        try:
            T = max(1, int(self.thick.get()))
        except (tk.TclError, ValueError):
            T = 1
        e1, e2, n = self.basis()
        a = (np.arange(W) + 0.5 - W / 2) / self.zoom
        b = -(np.arange(H) + 0.5 - H / 2) / self.zoom
        A, B = np.meshgrid(a.astype(np.float32), b.astype(np.float32))
        c0 = np.array(self.app.cur, np.float32)
        base = (c0[:, None, None] + e1[:, None, None].astype(np.float32) * A
                + e2[:, None, None].astype(np.float32) * B)
        acc = np.zeros((H, W), np.float32)
        cnt = np.zeros((H, W), np.float32)
        for t in np.arange(T) - (T - 1) / 2.0:
            s = self._sample(base + np.float32(t) * n[:, None, None].astype(np.float32))
            ok = np.isfinite(s)
            acc[ok] += s[ok]
            cnt[ok] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            img = np.where(cnt > 0, acc / cnt, np.nan)
        photo = to_photo(self.app.to_gray(img))
        c = self.canvas
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=photo)
        self.photos = [photo]
        cx, cy, r = W / 2, H / 2, 8
        c.create_line(cx - r, cy, cx - 2, cy, fill=CURSOR)
        c.create_line(cx + 2, cy, cx + r, cy, fill=CURSOR)
        c.create_line(cx, cy - r, cx, cy - 2, fill=CURSOR)
        c.create_line(cx, cy + 2, cx, cy + r, fill=CURSOR)
        x, y, z = self.app.cur
        c.create_text(6, 4, anchor="nw", fill=CROSS,
                      text="centre %d,%d,%d   angles %.1f/%.1f/%.1f   thick %d   "
                           "zoom %.2f" % (x + 1, y + 1, z + 1,
                                          *(q.get() for q in self.ang), T, self.zoom))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="3dmod-style MRC viewer without OpenGL")
    ap.add_argument("file")
    ap.add_argument("--xyz", action="store_true", help="open the XYZ view")
    ap.add_argument("--slicer", action="store_true", help="open the Slicer view")
    ap.add_argument("--zap", action="store_true",
                    help="open a Zap view (default if no view is given)")
    args = ap.parse_args()

    vol = Volume(args.file)
    root = tk.Tk()
    app = App(root, vol)
    if args.zap or not (args.xyz or args.slicer):
        ZapView(app)
    if args.xyz:
        XYZView(app)
    if args.slicer:
        SlicerView(app)
    root.mainloop()


if __name__ == "__main__":
    main()
