#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "pillow", "mrcfile"]
# ///
"""
warp_tomostar_tilt_select_v2.py - web-based tilt-image curation for Warp/M .tomostar files.

Usage
-----
    python warp_tomostar_tilt_select_v2.py --micrograph_dir warp_frameseries/average/ \
                          --input_dir tomostar --backup_dir orig_tomostar --port 8765

Then open http://localhost:8765 in a browser (use an SSH tunnel when the
data is on a remote machine:  ssh -L 8765:localhost:8765 user@host).

Saving (v2): edits are autosaved IN PLACE in --input_dir. Before a file is
changed for the first time, its original is copied to --backup_dir
(default orig_tomostar); a backup is never overwritten. "Finish" also copies
the untouched files to --backup_dir, so it ends up holding every original.
Restarting picks up where you left off. Undo everything with --restore.

Order: --order desc shows 60 ... -60; --order abs shows 60,-60,57,-57,...
(the high tilts first, for quick screening). Toggle in the UI or press O.

Previews
--------
256x256 auto-contrasted PNGs are cached in --preview_dir (default
tomostar_preview).  --preview_mode controls when they are generated:
    concurrent (default)  start the server right away and generate in the background;
                          any image the browser asks for that is not ready yet is
                          generated immediately on request.
    before                generate everything first, then start the server.
    only                  generate everything and exit (no server).
    none                  no background generation; generate on demand only.

Speed: preview generation is limited by disk I/O, not compute (a GPU would
not help). By default only 4 rows of every binned output row are read
(--rows_per_bin 4), ~5x less data for a 10k x 8k image; use 0 for exact,
full-read binning. Raise --workers on parallel/network file systems.

Requirements: numpy, Pillow.  `mrcfile` is used if installed, otherwise a
built-in minimal MRC reader is used.
"""

import argparse
import json
import os
import shutil
import signal
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image

PREVIEW_SIZE = 256

# ----------------------------------------------------------------------------
# MRC reading
# ----------------------------------------------------------------------------
_MRC_DTYPES = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16, 12: np.float16}


def mrc_header(path):
    """Return (nx, ny, nz, numpy dtype, data offset) from an MRC2014 header."""
    with open(path, "rb") as f:
        header = f.read(1024)
    endian = "<"
    nx, ny, nz, mode = (int(v) for v in np.frombuffer(header[:16], dtype="<i4"))
    if not (0 < nx < 1_000_000):  # big-endian file
        endian = ">"
        nx, ny, nz, mode = (int(v) for v in np.frombuffer(header[:16], dtype=">i4"))
    if mode not in _MRC_DTYPES:
        raise ValueError(f"Unsupported MRC mode {mode}")
    nsymbt = int(np.frombuffer(header[92:96], dtype=endian + "i4")[0])
    dt = np.dtype(_MRC_DTYPES[mode]).newbyteorder(endian)
    return nx, ny, nz, dt, 1024 + nsymbt


def _read_mrcfile(path):
    import warnings
    import mrcfile
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mrcfile.open(path, permissive=True) as m:
            d = np.asarray(m.data, dtype=np.float32)
    return d if d.ndim == 2 else d.mean(axis=0)


def _bin_factor(nx, ny, size):
    # integer binning to ~2x the preview size (anti-aliased); exact resize later
    return max(1, int(max(ny, nx) // (size * 2)))


def read_mrc_binned(path, size, rows_per_bin=0):
    """Read an MRC image binned to ~2*size px. Returns float32 2D array.

    rows_per_bin > 0 reads only that many rows (from the middle) of every
    b-row band instead of the whole file: much less disk I/O, with the full
    column averaging kept. 0 = read everything (exact binning).
    """
    try:
        nx, ny, nz, dt, off = mrc_header(path)
    except ValueError:
        img = _read_mrcfile(path)
        ny, nx = img.shape
        b = _bin_factor(nx, ny, size)
        return img[: ny // b * b, : nx // b * b].reshape(ny // b, b, nx // b, b).mean(axis=(1, 3))
    b = _bin_factor(nx, ny, size)
    nyb, nxb = ny // b, nx // b
    rowbytes = nx * dt.itemsize
    k = rows_per_bin
    if nz != 1 or k <= 0 or k >= b:
        with open(path, "rb") as f:
            f.seek(off)
            data = np.fromfile(f, dtype=dt, count=nx * ny * nz).reshape(nz, ny, nx)
        img = data[0] if nz == 1 else data.mean(axis=0, dtype=np.float32)
        img = img[: nyb * b, : nxb * b].astype(np.float32, copy=False)
        return img.reshape(nyb, b, nxb, b).mean(axis=(1, 3))
    out = np.empty((nyb, k, nx), dtype=np.float32)
    first = (b - k) // 2
    fd = os.open(path, os.O_RDONLY)
    try:
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)  # no wasted read-ahead
        for i in range(nyb):
            buf = os.pread(fd, k * rowbytes, off + (i * b + first) * rowbytes)
            out[i] = np.frombuffer(buf, dtype=dt).reshape(k, nx)
    finally:
        os.close(fd)
    out = out[:, :, : nxb * b].reshape(nyb, k, nxb, b)
    return out.mean(axis=(1, 3))


def make_preview(mrc_path, png_path, size=PREVIEW_SIZE, flip_y=True, rows_per_bin=0):
    """Bin, auto-contrast and save a size x size PNG. Returns png_path."""
    img = read_mrc_binned(mrc_path, size, rows_per_bin)
    # auto-contrast: robust percentile clip
    lo, hi = np.percentile(img, (0.5, 99.5))
    if hi <= lo:
        hi = lo + 1.0
    img = np.clip((img - lo) / (hi - lo), 0, 1)
    if flip_y:  # MRC origin is bottom-left; match IMOD/3dmod orientation
        img = img[::-1]
    pil = Image.fromarray((img * 255).astype(np.uint8), mode="L")
    pil.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(pil, ((size - pil.width) // 2, (size - pil.height) // 2))
    os.makedirs(os.path.dirname(png_path) or ".", exist_ok=True)
    tmp = png_path + f".tmp{os.getpid()}_{threading.get_ident()}.png"
    canvas.save(tmp, optimize=False)
    os.replace(tmp, png_path)  # atomic: never serve half-written files
    return png_path


def _worker_init():
    # Ctrl+C is handled by the main process, which then terminates workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        os.nice(10)  # keep the web UI responsive while previews are generated
    except (OSError, AttributeError):
        pass


def _preview_job(args):
    mrc, png, flip, rpb = args
    try:
        make_preview(mrc, png, flip_y=flip, rows_per_bin=rpb)
        return png, None
    except Exception as e:  # noqa: BLE001
        return png, f"{mrc}: {e}"


# ----------------------------------------------------------------------------
# .tomostar (STAR) parsing / writing
# ----------------------------------------------------------------------------
NAME_COLS = ["_wrpMovieName", "_rlnMicrographMovieName", "_rlnMicrographName", "_rlnImageName"]
ANGLE_COLS = ["_wrpAngleTilt", "_rlnAngleTilt", "_rlnTomoNominalStageTiltAngle"]


class TomoStar:
    """Keeps the original text so output is identical except for removed rows."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        with open(path) as f:
            lines = f.read().splitlines()
        self.header, self.rows, self.footer, self.columns = [], [], [], []
        i = 0
        while i < len(lines) and lines[i].strip() != "loop_":
            self.header.append(lines[i]); i += 1
        if i == len(lines):
            raise ValueError(f"No loop_ found in {path}")
        self.header.append(lines[i]); i += 1
        while i < len(lines) and (lines[i].strip().startswith("_") or not lines[i].strip()) and not self.rows:
            if lines[i].strip().startswith("_"):
                self.columns.append(lines[i].split()[0])
            elif self.columns:  # blank line after column block ends header
                pass
            self.header.append(lines[i]); i += 1
        while i < len(lines):
            s = lines[i].strip()
            if not s or s.startswith("data_") or s.startswith("loop_"):
                break
            if not s.startswith("#"):
                self.rows.append(lines[i])
            i += 1
        self.footer = lines[i:]

        ncol = _find_col(self.columns, NAME_COLS, default=0)
        acol = _find_col(self.columns, ANGLE_COLS, contains="AngleTilt")
        self.images = []
        for k, row in enumerate(self.rows):
            f = row.split()
            movie = f[ncol].strip("'\"")
            stem = os.path.splitext(os.path.basename(movie))[0]
            angle = float(f[acol]) if acol is not None else _angle_from_name(stem, k)
            self.images.append({"idx": k, "movie": movie, "stem": stem, "angle": angle})

    def write(self, out_path, selected):
        sel = set(selected)
        kept = [r for k, r in enumerate(self.rows) if k in sel]
        text = "\n".join(self.header + kept + self.footer)
        with open(out_path, "w") as f:
            f.write(text + "\n")


def _find_col(columns, preferred, default=None, contains=None):
    for p in preferred:
        if p in columns:
            return columns.index(p)
    if contains:
        for k, c in enumerate(columns):
            if contains.lower() in c.lower():
                return k
    return default


def _angle_from_name(stem, fallback):
    try:
        return float(stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return float(fallback)


# ----------------------------------------------------------------------------
# Application state
# ----------------------------------------------------------------------------
def _listdir_set(d, ext):
    try:
        return {f[: -len(ext)] for f in os.listdir(d) if f.endswith(ext)}
    except FileNotFoundError:
        return set()


class App:
    """Edits are autosaved IN PLACE in input_dir. Before a file is changed for the
    first time, its original is copied (byte-exact) to backup_dir. A backup is
    never overwritten, so backup_dir always holds the true originals.
    'Finish' copies the originals of untouched files to backup_dir as well."""

    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        os.makedirs(a.backup_dir, exist_ok=True)
        names = sorted(n for n in os.listdir(a.input_dir) if n.endswith(".tomostar"))
        if not names:
            sys.exit(f"No .tomostar files found in {a.input_dir}")
        backups = {n + ".tomostar" for n in _listdir_set(a.backup_dir, ".tomostar")}
        self.tomos = {}      # name -> TomoStar of the ORIGINAL (full tilt list)
        self.selected = {}   # name -> set of original row indices currently kept
        self.backed = set()  # names whose original is safe in backup_dir
        resumed = 0
        for n in names:
            inp, bkp = os.path.join(a.input_dir, n), os.path.join(a.backup_dir, n)
            try:
                if n in backups:
                    orig, cur = TomoStar(bkp), TomoStar(inp)
                    cur_movies = {i["movie"] for i in cur.images}
                    orig_movies = {i["movie"] for i in orig.images}
                    if not cur_movies <= orig_movies:
                        print(f"[warn] skipping {n}: it has tilts that are not in its backup "
                              f"{bkp} (backup from a different dataset?). Fix or move the backup.")
                        continue
                    self.tomos[n] = orig
                    self.selected[n] = {i["idx"] for i in orig.images if i["movie"] in cur_movies}
                    self.backed.add(n)
                    resumed += len(self.selected[n]) != len(orig.rows)
                else:
                    self.tomos[n] = TomoStar(inp)
                    self.selected[n] = set(range(len(self.tomos[n].rows)))
            except Exception as e:  # noqa: BLE001
                print(f"[warn] skipping {n}: {e}")
        orphans = sorted(backups - set(names))
        if orphans:
            print(f"[warn] {len(orphans)} backup(s) in {a.backup_dir} have no file in {a.input_dir} "
                  f"(e.g. {orphans[0]}); ignored")
        if resumed:
            print(f"[resume] {resumed} file(s) already have tilts removed (originals in {a.backup_dir})")
        self.order = list(self.tomos)
        # one directory listing each instead of thousands of stat() calls
        self.mrc_set = _listdir_set(a.micrograph_dir, ".mrc")
        self.png_set = _listdir_set(a.preview_dir, ".png")
        self.last_saved = None
        self.progress = {"total": 0, "done": 0, "errors": 0, "running": False}
        self.executor = None

    def kill_workers(self):
        ex = self.executor
        if ex is None:
            return
        procs = list((getattr(ex, "_processes", None) or {}).values())  # grab before shutdown clears it
        for proc in procs:
            try:
                proc.kill()  # SIGKILL: workers are mid-numpy and only write via atomic rename
            except Exception:  # noqa: BLE001
                pass
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception:  # noqa: BLE001
            pass

    # ---- paths
    def mrc_path(self, stem):
        return os.path.join(self.a.micrograph_dir, stem + ".mrc")

    def png_path(self, stem):
        return os.path.join(self.a.preview_dir, stem + ".png")

    def all_stems(self):
        seen, out = set(), []
        for n in self.order:
            for img in self.tomos[n].images:
                if img["stem"] not in seen:
                    seen.add(img["stem"]); out.append(img["stem"])
        return out

    # ---- preview generation
    def generate_previews(self, block):
        stems = self.all_stems()
        todo = [s for s in stems if s not in self.png_set and s in self.mrc_set]
        missing = [s for s in stems if s not in self.mrc_set]
        if missing:
            print(f"[warn] {len(missing)} referenced .mrc files not found in {self.a.micrograph_dir} "
                  f"(e.g. {self.mrc_path(missing[0])})")
        self.progress.update(total=len(todo), done=0, errors=0, running=bool(todo))
        if not todo:
            print("[preview] all previews already present")
            return

        def run():
            t0 = time.time()
            print(f"[preview] generating {len(todo)} previews with {self.a.workers} workers -> {self.a.preview_dir}")
            jobs = {(self.mrc_path(s), self.png_path(s), not self.a.no_flip, self.a.rows_per_bin): s for s in todo}
            ex = ProcessPoolExecutor(max_workers=self.a.workers, initializer=_worker_init)
            self.executor = ex
            try:
                futs = {ex.submit(_preview_job, j): s for j, s in jobs.items()}
                for fut in as_completed(futs):
                    _, err = fut.result()
                    self.progress["done"] += 1
                    if err:
                        self.progress["errors"] += 1
                        print(f"[preview error] {err}")
                    else:
                        self.png_set.add(futs[fut])
                    if block and self.progress["done"] % 100 == 0:
                        print(f"  {self.progress['done']}/{len(todo)}")
            finally:
                ex.shutdown(wait=False, cancel_futures=True)
                self.executor = None
            self.progress["running"] = False
            print(f"[preview] done in {time.time() - t0:.1f} s")

        if block:
            run()
        else:
            threading.Thread(target=run, daemon=True).start()

    def get_png(self, stem):
        p = self.png_path(stem)
        if stem not in self.png_set:
            if stem not in self.mrc_set:
                return None
            if not os.path.exists(p):  # not yet done by the background pool
                make_preview(self.mrc_path(stem), p, flip_y=not self.a.no_flip,
                             rows_per_bin=self.a.rows_per_bin)
            self.png_set.add(stem)
        return p

    # ---- API payloads
    def state(self):
        files, images = [], {}
        for n in self.order:
            t = self.tomos[n]
            files.append({"name": n, "n": len(t.rows), "saved": n in self.backed})
            images[n] = [[i["idx"], i["stem"], round(i["angle"], 2), i["stem"] in self.mrc_set]
                         for i in sorted(t.images, key=lambda i: -i["angle"])]  # + -> -
        return {"files": files, "images": images,
                "selected": {n: sorted(v) for n, v in self.selected.items()},
                "input_dir": os.path.abspath(self.a.input_dir),
                "backup_dir": os.path.abspath(self.a.backup_dir),
                "order": self.a.order, "progress": self.progress}

    def _backup(self, n):
        """Copy the untouched original to backup_dir (never overwrites a backup)."""
        if n in self.backed:
            return
        src, dst = os.path.join(self.a.input_dir, n), os.path.join(self.a.backup_dir, n)
        if os.path.exists(dst):  # appeared since startup: keep it, never overwrite
            self.backed.add(n)
            return
        tmp = dst + ".tmp"
        shutil.copy2(src, tmp)
        if os.path.getsize(tmp) != os.path.getsize(src):
            os.remove(tmp)
            raise IOError(f"backup of {n} is incomplete; input file not modified")
        os.replace(tmp, dst)
        self.backed.add(n)

    def _write(self, n):
        self._backup(n)  # raises -> input is left untouched
        t = self.tomos[n]
        inp = os.path.join(self.a.input_dir, n)
        tmp = inp + ".tmp"
        if len(self.selected[n]) == len(t.rows):  # everything kept: exact original
            shutil.copy2(os.path.join(self.a.backup_dir, n), tmp)
        else:
            t.write(tmp, self.selected[n])
        os.replace(tmp, inp)  # atomic: a crash never leaves a half-written file

    def write_log(self):
        lines = ["# file\tkept/total\tremoved_angles"]
        for n in self.order:
            t, sel = self.tomos[n], self.selected[n]
            if len(sel) != len(t.rows):
                rem = sorted((i["angle"] for i in t.images if i["idx"] not in sel), reverse=True)
                lines.append(f"{n}\t{len(sel)}/{len(t.rows)}\t" + " ".join(f"{a:g}" for a in rem))
        tmp = os.path.join(self.a.backup_dir, "tilt_select_log.tsv.tmp")
        with open(tmp, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, tmp[:-4])

    def set_selection(self, n, idxs):
        """Store and immediately write this one file (autosave)."""
        with self.lock:
            valid = set(range(len(self.tomos[n].rows)))
            new = set(int(i) for i in idxs) & valid
            if new != self.selected[n]:
                old = self.selected[n]
                self.selected[n] = new
                try:
                    self._write(n)
                except Exception:
                    self.selected[n] = old  # keep server state == file on disk
                    raise
                self.write_log()
                self.last_saved = time.strftime("%H:%M:%S")
                if self.a.verbose:
                    print(f"[autosave] {n} {len(new)}/{len(valid)}")
            return self.last_saved

    def finish(self):
        """Back up the originals of all untouched files too."""
        with self.lock:
            todo = [n for n in self.order if n not in self.backed]
            for n in todo:
                self._backup(n)
            self.write_log()
            mod = sum(len(self.selected[n]) != len(self.tomos[n].rows) for n in self.order)
            return {"copied": len(todo), "total": len(self.order), "modified": mod,
                    "backup_dir": os.path.abspath(self.a.backup_dir), "time": time.strftime("%H:%M:%S")}


def restore(input_dir, backup_dir):
    """Copy every original from backup_dir back into input_dir (undo all edits)."""
    names = sorted(n for n in os.listdir(backup_dir) if n.endswith(".tomostar"))
    for n in names:
        dst = os.path.join(input_dir, n)
        shutil.copy2(os.path.join(backup_dir, n), dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    print(f"[restore] copied {len(names)} original(s) from {backup_dir} back to {input_dir}")


# ----------------------------------------------------------------------------
# HTTP server
# ----------------------------------------------------------------------------
def make_handler(app):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive: no new connection per thumbnail

        def log_message(self, fmt, *args):
            if app.a.verbose:
                super().log_message(fmt, *args)

        def _send(self, code, body, ctype="application/json", cache=False):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, separators=(",", ":")).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=604800" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path in ("/", "/index.html"):
                    return self._send(200, INDEX_HTML, "text/html; charset=utf-8")
                if path == "/api/state":
                    return self._send(200, app.state())
                if path == "/api/progress":
                    return self._send(200, app.progress)
                if path.startswith("/preview/"):
                    stem = os.path.basename(path[len("/preview/"):])
                    if stem.endswith(".png"):
                        stem = stem[:-4]
                    p = app.get_png(stem)
                    if p is None:
                        return self._send(404, b"missing mrc", "text/plain")
                    with open(p, "rb") as f:
                        return self._send(200, f.read(), "image/png", cache=True)
                return self._send(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # noqa: BLE001
                print(f"[error] GET {path}: {e}")
                self._send(500, {"error": str(e)})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if path == "/api/select":
                    if body.get("name") not in app.tomos:
                        return self._send(404, {"error": "unknown file"})
                    t = app.set_selection(body["name"], body.get("selected", []))
                    return self._send(200, {"ok": True, "time": t})
                if path == "/api/finish":
                    res = app.finish()
                    print(f"[finish] backed up {res['copied']} untouched file(s); {res['total']} originals in "
                          f"{res['backup_dir']} ({res['modified']} files with tilts removed)")
                    return self._send(200, res)
                return self._send(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # noqa: BLE001
                print(f"[error] POST {path}: {e}")
                self._send(500, {"error": str(e)})

    return H


# ----------------------------------------------------------------------------
# Front end
# ----------------------------------------------------------------------------
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Tilt Select v2</title>
<style>
:root{--bg:#15171a;--panel:#1d2024;--line:#2c3036;--text:#d8dce2;--mute:#8b929c;
      --acc:#4fa3ff;--ok:#3ccf8e;--bad:#ff5d5d;--warn:#ffb84d;--tile:256px}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);
  font:13px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
#top{height:48px;display:flex;align-items:center;gap:8px;padding:0 12px;
  background:var(--panel);border-bottom:1px solid var(--line)}
#top .title{font-weight:600;margin-right:8px}
#top .sep{width:1px;height:24px;background:var(--line);margin:0 4px}
button{background:#2a2f36;color:var(--text);border:1px solid #3a4048;border-radius:6px;
  padding:5px 10px;cursor:pointer;font:inherit}
button:hover{background:#343a42}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
#sync{display:flex;align-items:center;gap:6px;white-space:nowrap}
#sync .dot{width:9px;height:9px;border-radius:50%;background:var(--ok)}
#sync.busy .dot{background:var(--warn)}
#sync.err .dot{background:var(--bad)} #sync.err{color:var(--bad)}
#status{color:var(--mute);margin-left:auto;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  min-width:0;flex:1;text-align:right}
#top > *{flex-shrink:0;white-space:nowrap}
#top > #status{flex-shrink:1}
select{background:#2a2f36;color:var(--text);border:1px solid #3a4048;border-radius:6px;padding:4px 6px;font:inherit}
#prog{color:var(--mute)}
input[type=range]{width:110px}
#main{display:flex;height:calc(100% - 48px)}
#side{width:270px;min-width:200px;display:flex;flex-direction:column;
  background:var(--panel);border-right:1px solid var(--line)}
#filter{margin:8px;padding:6px 8px;background:#111316;color:var(--text);
  border:1px solid var(--line);border-radius:6px}
#outinfo{padding:0 10px 6px;color:var(--mute);font-size:12px}
#files{overflow-y:auto;flex:1}
.f{padding:6px 10px;cursor:pointer;display:flex;gap:6px;align-items:center;
  border-left:3px solid transparent;font-family:ui-monospace,Menlo,monospace;font-size:12px}
.f:hover{background:#252a30}
.f.cur{background:#26334a;border-left-color:var(--acc)}
.f .n{flex:1;overflow:hidden;text-overflow:ellipsis}
.f .c{color:var(--mute)}
.f.mod .c{color:var(--warn)}
.f .s{width:12px;text-align:center;color:#555c66}
.f.saved .s{color:var(--ok)}
.f.pend .s{color:var(--bad)}
#gwrap{flex:1;overflow-y:auto;padding:12px}
#ghead{display:flex;gap:12px;align-items:baseline;margin-bottom:10px}
#ghead h2{margin:0;font-size:15px;font-family:ui-monospace,Menlo,monospace}
#ghead .c{color:var(--mute)}
#gallery{display:grid;grid-template-columns:repeat(auto-fill,var(--tile));gap:8px}
.t{position:relative;width:var(--tile);height:var(--tile);cursor:pointer;border-radius:4px;overflow:hidden;
  outline:3px solid var(--ok);outline-offset:-3px;user-select:none;background:#000}
.t img{display:block;width:100%;height:100%}
.t .lab{position:absolute;left:0;right:0;bottom:0;padding:3px 6px;display:flex;
  justify-content:space-between;background:linear-gradient(transparent,rgba(0,0,0,.8));
  font-size:12px;font-weight:600;text-shadow:0 1px 2px #000}
.t.off{outline-color:var(--bad)}
.t.off img{opacity:.28;filter:grayscale(1)}
.t.off::after{content:"✕";position:absolute;top:2px;right:7px;color:var(--bad);
  font-size:calc(var(--tile)*.12 + 8px);font-weight:700}
.t.nomrc img{visibility:hidden}
.t.nomrc::before{content:"mrc not found";position:absolute;top:45%;width:100%;
  text-align:center;color:var(--bad)}
.hint{color:var(--mute);font-size:12px}
kbd{background:#2a2f36;border:1px solid #3a4048;border-radius:3px;padding:0 4px;font-size:11px}
</style></head>
<body>
<div id="top">
  <span class="title">Tilt Select <span style="color:var(--mute);font-weight:400">v2</span></span>
  <span id="sync" title="Every change is saved in place in the input folder; originals are kept in the backup folder"><span class="dot"></span><span id="synctxt">Autosave on</span></span>
  <button id="finish" class="primary" title="Back up the originals of all untouched files too">Finish</button>
  <span class="sep"></span>
  <button id="selAll" title="A">Select all</button>
  <button id="deselAll" title="D">Deselect all</button>
  <button id="invert" title="I">Invert</button>
  <button id="reset" title="Restore this file to how it was when you opened it">Revert file</button>
  <span class="sep"></span>
  <label title="O">Order <select id="order">
    <option value="desc">60 → −60</option><option value="abs">60, −60, 57, −57…</option></select></label>
  <span class="sep"></span>
  <span>Zoom</span>
  <button id="zout" title="-">−</button>
  <input id="zoom" type="range" min="64" max="768" step="16" value="256">
  <button id="zin" title="+">+</button>
  <span id="zval" class="hint">256px</span>
  <span id="prog"></span>
  <span id="status"></span>
</div>
<div id="main">
  <div id="side">
    <input id="filter" placeholder="Filter files…">
    <div id="outinfo"></div>
    <div id="files"></div>
    <div class="hint" style="padding:8px 10px;border-top:1px solid var(--line)">
      <span style="color:var(--ok)">●</span> original backed up · <span style="color:#555c66">●</span> not yet<br>
      Click = toggle · Shift+click = toggle range<br>
      <kbd>↑</kbd><kbd>↓</kbd> file · <kbd>A</kbd> all · <kbd>D</kbd> none · <kbd>I</kbd> invert ·
      <kbd>O</kbd> order · <kbd>+</kbd><kbd>−</kbd> zoom
    </div>
  </div>
  <div id="gwrap">
    <div id="ghead"><h2 id="gname"></h2><span id="gcount" class="c"></span></div>
    <div id="gallery"></div>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
let files = [], byName = {}, images = {}, sel = {}, opened = {}, rowEl = {};
let cur = null, lastClick = null, outputDir = "", backupDir = "", order = "desc";
const views = {};   // name -> images in the current display order
function view(name) {
  if (!views[name]) {
    const a = images[name].slice();   // server sends 60 -> -60
    if (order === "abs") a.sort((x, y) => Math.abs(y[2]) - Math.abs(x[2]) || y[2] - x[2]);
    views[name] = a;
  }
  return views[name];
}
function setOrder(o) {
  order = o; $("order").value = o;
  for (const k in views) delete views[k];
  if (cur) { const y = $("gwrap").scrollTop; openFile(cur); $("gwrap").scrollTop = y; }
}
const unsynced = new Map();   // name -> true while the server hasn't confirmed the latest state
let syncTimer = null, retryTimer = null, inflight = false;

async function api(url, body) {
  const r = await fetch(url, body ? {method:"POST", headers:{"Content-Type":"application/json"},
                                      body:JSON.stringify(body)} : {});
  if (!r.ok) throw new Error(r.status + " " + await r.text());
  return r.json();
}
const imgURL = stem => "/preview/" + encodeURIComponent(stem) + ".png";

// ---------- file list (built once, updated per row) ----------
function buildList() {
  const box = $("files"); box.innerHTML = "";
  for (const f of files) {
    const el = document.createElement("div");
    el.className = "f";
    el.innerHTML = '<span class="s">●</span><span class="n"></span><span class="c"></span>';
    el.querySelector(".n").textContent = f.name.replace(/\.tomostar$/, "");
    el.onclick = () => openFile(f.name);
    rowEl[f.name] = el; box.appendChild(el); updateRow(f.name);
  }
}
function updateRow(name) {
  const f = byName[name], el = rowEl[name], k = sel[name].size;
  el.querySelector(".c").textContent = k + "/" + f.n;
  el.classList.toggle("mod", k !== f.n);
  el.classList.toggle("saved", f.saved);
  el.classList.toggle("pend", unsynced.has(name));
  el.classList.toggle("cur", name === cur);
  el.title = unsynced.has(name) ? "change not yet saved" : (f.saved ? "original backed up; edits saved in place" : "untouched (Finish will back it up)");
}
function updateOutInfo() {
  const n = files.filter(f => f.saved).length;
  $("outinfo").textContent = `${n} / ${files.length} originals backed up`;
}
function visibleNames() {
  return files.filter(f => rowEl[f.name].style.display !== "none").map(f => f.name);
}

// ---------- gallery ----------
function openFile(name) {
  if (cur && cur !== name) flushSync();          // save on move-away
  const prev = cur; cur = name; lastClick = null;
  if (prev) updateRow(prev);
  if (!opened[name]) opened[name] = new Set(sel[name]);
  $("gname").textContent = name;
  const frag = document.createDocumentFragment();
  view(name).forEach(([idx, stem, angle, has], pos) => {
    const t = document.createElement("div");
    t.className = "t" + (has ? "" : " nomrc");
    t.dataset.idx = idx; t.title = stem;
    t.innerHTML = `<img decoding="async" src="${has ? imgURL(stem) : ""}" alt="">` +
                  `<div class="lab"><span>${angle.toFixed(1)}°</span><span>#${idx + 1}</span></div>`;
    t.onclick = e => clickTile(pos, e.shiftKey);
    frag.appendChild(t);
  });
  $("gallery").replaceChildren(frag);
  paint(); updateRow(name);
  rowEl[name].scrollIntoView({block: "nearest"});
  $("gwrap").scrollTop = 0;
  setTimeout(prefetchAround, 50);
}

const prefetched = new Set();
function prefetchAround() {           // warm the browser cache for neighbouring files
  const v = visibleNames(), i = v.indexOf(cur);
  for (const d of [1, -1, 2, 3]) {
    const n = v[i + d];
    if (!n || prefetched.has(n)) continue;
    prefetched.add(n);
    for (const [, stem, , has] of images[n]) if (has) { const im = new Image(); im.src = imgURL(stem); }
  }
}

function clickTile(pos, shift) {
  const list = view(cur), s = sel[cur];
  const turnOn = !s.has(list[pos][0]);
  const [a, b] = shift && lastClick !== null ? [Math.min(lastClick, pos), Math.max(lastClick, pos)] : [pos, pos];
  for (let p = a; p <= b; p++) turnOn ? s.add(list[p][0]) : s.delete(list[p][0]);
  lastClick = pos; changed();
}
function paint() {
  const s = sel[cur];
  for (const t of $("gallery").children) t.classList.toggle("off", !s.has(+t.dataset.idx));
  $("gcount").textContent = `${s.size} / ${images[cur].length} selected`;
}

// ---------- autosave ----------
function changed() {
  paint();
  unsynced.set(cur, true); updateRow(cur); showSync();
  clearTimeout(syncTimer); syncTimer = setTimeout(syncAll, 400);
}
function flushSync() { clearTimeout(syncTimer); syncAll(); }

async function syncAll() {
  if (inflight) { clearTimeout(syncTimer); syncTimer = setTimeout(syncAll, 200); return; }
  if (!unsynced.size) { showSync(); return; }
  inflight = true; showSync();
  try {
    for (const name of [...unsynced.keys()]) {
      const snapshot = [...sel[name]];
      unsynced.delete(name);
      try {
        const r = await api("/api/select", {name, selected: snapshot});
        byName[name].saved = true; updateRow(name);
        if (r.time) $("status").textContent = `Autosaved ${name} at ${r.time}`;
      } catch (e) {
        if (!unsynced.has(name)) unsynced.set(name, true);
        updateRow(name);
        throw e;
      }
    }
    clearTimeout(retryTimer); retryTimer = null;
  } catch (e) {
    console.warn("sync failed", e);
    clearTimeout(retryTimer); retryTimer = setTimeout(syncAll, 3000);   // keep retrying
  } finally {
    inflight = false; updateOutInfo(); showSync();
  }
}
function showSync() {
  const el = $("sync"), txt = $("synctxt");
  el.className = "";
  if (retryTimer && unsynced.size) { el.className = "err"; txt.textContent = `Not saved: connection lost, retrying (${unsynced.size} file${unsynced.size > 1 ? "s" : ""})`; }
  else if (unsynced.size || inflight) { el.className = "busy"; txt.textContent = "Saving…"; }
  else txt.textContent = "All changes saved";
}

async function finish() {
  flushSync();
  for (let i = 0; i < 50 && (unsynced.size || inflight); i++) await new Promise(r => setTimeout(r, 100));
  if (unsynced.size) { alert("Some changes could not be saved yet (connection?). Try again in a moment."); return; }
  $("status").textContent = "Backing up untouched files…";
  try {
    const r = await api("/api/finish", {});
    files.forEach(f => { f.saved = true; updateRow(f.name); }); updateOutInfo();
    $("status").textContent = `Done ${r.time}: backed up ${r.copied} untouched file(s). All ${r.total} originals in ${r.backup_dir} (${r.modified} files with tilts removed)`;
  } catch (e) { $("status").textContent = "Finish FAILED: " + e.message; alert("Finish failed:\n" + e.message); }
}

// ---------- controls ----------
function setZoom(v) {
  v = Math.max(64, Math.min(768, v));
  $("zoom").value = v; $("zval").textContent = v + "px";
  document.documentElement.style.setProperty("--tile", v + "px");
  try { localStorage.setItem("tiltZoom", v); } catch (e) {}
}
$("finish").onclick = finish;
$("selAll").onclick = () => { if (!cur) return; images[cur].forEach(i => sel[cur].add(i[0])); changed(); };
$("deselAll").onclick = () => { if (!cur) return; sel[cur].clear(); changed(); };
$("invert").onclick = () => { if (!cur) return;
  sel[cur] = new Set(images[cur].map(i => i[0]).filter(i => !sel[cur].has(i))); changed(); };
$("reset").onclick = () => { if (!cur) return; sel[cur] = new Set(opened[cur]); changed(); };
$("zoom").oninput = e => setZoom(+e.target.value);
$("order").onchange = e => { setOrder(e.target.value); e.target.blur(); };
$("zin").onclick = () => setZoom(+$("zoom").value + 32);
$("zout").onclick = () => setZoom(+$("zoom").value - 32);
$("filter").oninput = () => {
  const q = $("filter").value.toLowerCase();
  for (const f of files) rowEl[f.name].style.display = !q || f.name.toLowerCase().includes(q) ? "" : "none";
};
$("gwrap").addEventListener("wheel", e => {
  if (e.ctrlKey) { e.preventDefault(); setZoom(+$("zoom").value + (e.deltaY < 0 ? 32 : -32)); }
}, {passive: false});
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.ctrlKey || e.metaKey || e.altKey) return;
  const v = visibleNames(), i = v.indexOf(cur);
  if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); if (i < v.length - 1) openFile(v[i + 1]); }
  else if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); if (i > 0) openFile(v[i - 1]); }
  else if (e.key === "a") $("selAll").click();
  else if (e.key === "d") $("deselAll").click();
  else if (e.key === "i") $("invert").click();
  else if (e.key === "o") setOrder(order === "desc" ? "abs" : "desc");
  else if (e.key === "+" || e.key === "=") $("zin").click();
  else if (e.key === "-") $("zout").click();
});
window.addEventListener("beforeunload", e => { if (unsynced.size) { e.preventDefault(); e.returnValue = ""; } });
window.addEventListener("online", () => syncAll());

async function pollProgress() {
  try {
    const p = await api("/api/progress");
    $("prog").textContent = p.running ? `Previews ${p.done}/${p.total}` : (p.errors ? `${p.errors} preview errors` : "");
    if (p.running) setTimeout(pollProgress, 3000);
  } catch (e) { setTimeout(pollProgress, 5000); }
}

(async () => {
  let z = 256; try { z = +localStorage.getItem("tiltZoom") || 256; } catch (e) {}
  setZoom(z);
  const st = await api("/api/state");
  files = st.files; images = st.images; outputDir = st.input_dir; backupDir = st.backup_dir;
  setOrder(st.order);
  for (const f of files) { byName[f.name] = f; sel[f.name] = new Set(st.selected[f.name]); }
  buildList(); updateOutInfo(); showSync();
  $("status").textContent = `Saving to ${outputDir} · originals in ${backupDir}`;
  if (files.length) openFile(files[0].name);
  pollProgress();
})();
</script>
</body></html>
"""


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--micrograph_dir", required=True, help="folder with tilt averages (.mrc), e.g. warp_frameseries/average/")
    ap.add_argument("--input_dir", required=True,
                    help="folder with .tomostar files; edits are saved here (in place)")
    ap.add_argument("--backup_dir", default="orig_tomostar",
                    help="originals are copied here before the first change (default: orig_tomostar)")
    ap.add_argument("--order", default="desc", choices=["desc", "abs"],
                    help="initial gallery order: desc = 60..-60, abs = 60,-60,57,-57,... (toggle in the UI)")
    ap.add_argument("--restore", action="store_true",
                    help="copy all originals from --backup_dir back into --input_dir and exit (undo everything)")
    ap.add_argument("--preview_dir", default="tomostar_preview", help="PNG preview cache (default: tomostar_preview)")
    ap.add_argument("--preview_mode", default="concurrent", choices=["concurrent", "before", "only", "none"])
    ap.add_argument("--workers", type=int, default=8,
                    help="processes for preview generation (default 8)")
    ap.add_argument("--port", type=int, default=8765,
                    help="preferred port; if busy, the next free port is used")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow access from other machines")
    ap.add_argument("--rows_per_bin", type=int, default=4,
                    help="fast previews: read only N rows per output pixel row instead of the whole "
                         "image (default 4, ~5x less disk I/O for large images). 0 = read everything")
    ap.add_argument("--no_flip", action="store_true", help="do not flip images vertically")
    ap.add_argument("--verbose", action="store_true", help="log every HTTP request")
    a = ap.parse_args()

    if os.path.abspath(a.input_dir) == os.path.abspath(a.backup_dir):
        sys.exit("--backup_dir must be different from --input_dir")
    if a.restore:
        restore(a.input_dir, a.backup_dir)
        return
    app = App(a)

    def quit_now(signum=None, frame=None):
        print("\n[quit] stopping preview workers…")
        app.kill_workers()
        print("bye (all changes were already autosaved)")
        sys.stdout.flush()
        os._exit(0)  # don't wait for queued preview jobs

    signal.signal(signal.SIGINT, quit_now)
    signal.signal(signal.SIGTERM, quit_now)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, quit_now)  # SSH session closed
    n_img = sum(len(t.rows) for t in app.tomos.values())
    print(f"Loaded {len(app.tomos)} tomostar files, {n_img} tilt images")

    if a.preview_mode in ("before", "only"):
        app.generate_previews(block=True)
        if a.preview_mode == "only":
            return
    elif a.preview_mode == "concurrent":
        app.generate_previews(block=False)

    srv = None
    for port in range(a.port, a.port + 100):
        try:
            srv = ThreadingHTTPServer((a.host, port), make_handler(app))
            break
        except OSError as e:
            if e.errno not in (98, 48, 10048):  # EADDRINUSE on Linux / macOS / Windows
                raise
    if srv is None:
        sys.exit(f"No free port found in {a.port}-{a.port + 99}")
    if port != a.port:
        print(f"[port] {a.port} is in use (another viewer still running?), using {port} instead")
    a.port = port
    srv.daemon_threads = True
    print(f"\n  Open http://localhost:{a.port}   (Ctrl+C to quit)\n")
    srv.serve_forever()


if __name__ == "__main__":
    main()
