#!/usr/bin/env python3
"""Final experimental workflow layout, updated 2026-12-23; scientific calculations unchanged."""

from __future__ import annotations

import argparse
import itertools
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fig5_v7_mpl"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
import matplotlib.patheffects as path_effects
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D, Bbox
from scipy.spatial import cKDTree
from scipy.special import gammaln, lpmv


from inputs import GRID, GRAVITY, load_rasters
from figstyle import FIG
ROOT = GRID
OUTPUT = FIG / "fig5_framework.png"
CNN_CODE = str(Path(__file__).resolve().parents[1] / "cnn")
RAW_STATIONS = GRAVITY
DPI = 400
WIDTH, HEIGHT = 180.0, 150.0
NAVY = "#234E70"
BLUE = "#568BB5"
LIGHT = "#DCEAF5"
ACCENT = "#C66B3D"
PALE_ACCENT = "#F5E3D8"
DISTANCE_RAMP = ("#EDC2A8", "#D9895F", "#9E4E27")
INK = "#2B2B2B"
GRID = "#C8C8C8"
BUFFER_GRAY = "#E3E3E3"
CARD_BODY = "#FBFCFD"
TINTS = dict(a="#EEF4FA", b="#E4EEF7", c="#D9E7F3", d="#CEE0EF")
SEQ = LinearSegmentedColormap.from_list("fig5_seq", ["#F7FAFC", LIGHT, BLUE, NAVY])
DIV = LinearSegmentedColormap.from_list("fig5_div", [NAVY, BLUE, "#FAFAFA", PALE_ACCENT, ACCENT])
COS_LAT = np.cos(np.deg2rad(37.5))
WINDOW = (-107.0, -102.5, 38.0, 39.5)
POINT_SPACING = 0.075  # Grid separation in the cos(37.5)-scaled geographic plane.
N_DISPLAY = 330
SEED = 42

# The spec allows +/- 2 mm. Shift b/c up by 2 mm, and give d 3.5 mm more
# height by moving its two edges by -2 / +1.5 mm. All gaps remain exactly 4 mm.
STAGES = {"a": (2.0, 41.0), "b": (45.0, 79.0),
          "c": (83.0, 114.0), "d": (118.0, 149.5)}
TITLES = {"a": "Data and sample construction", "b": "Spatial validation",
          "c": "Model evaluation", "d": "Gravity-field restoration"}
SECTIONS = {"a": "Sec. II-A, III-B", "b": "Sec. II-E",
            "c": "Sec. IV-B – IV-D", "d": "Sec. IV-E"}


def in_box(xy, bounds):
    x0, x1, y0, y1 = bounds
    return ((xy[:, 0] >= x0) & (xy[:, 0] < x1)
            & (xy[:, 1] >= y0) & (xy[:, 1] < y1))


def unit_sphere(xy):
    lon, lat = np.deg2rad(xy).T
    return np.column_stack([np.cos(lat) * np.cos(lon),
                            np.cos(lat) * np.sin(lon), np.sin(lat)])


def nearest_training(test, train):
    """Exact nearest neighbours on a sphere, not nearest displayed markers."""
    chord, indices = cKDTree(unit_sphere(train)).query(unit_sphere(test))
    return 2 * 6371.0088 * np.arcsin(np.clip(chord / 2, 0, 1)), indices


def block_depth(points, bounds):
    """Distance to the nearest geographic block edge, in kilometres."""
    lon, lat = np.deg2rad(points).T
    west, east, south, north = np.deg2rad(bounds)
    edges = np.column_stack([
        np.arcsin(np.abs(np.cos(lat) * np.sin(lon - west))),
        np.arcsin(np.abs(np.cos(lat) * np.sin(east - lon))),
        lat - south, north - lat,
    ])
    return 6371.0088 * edges.min(axis=1)


def marker_bboxes(collection):
    """Rendered marker bounds, including outline strokes, in display pixels."""
    positions = collection.get_offset_transform().transform(collection.get_offsets())
    scale = np.sqrt(collection.get_sizes()[0]) * DPI / 72
    extent = collection.get_paths()[0].get_extents()
    stroke = collection.get_linewidths()[0] * DPI / 72 if len(collection.get_edgecolors()) else 0
    return [Bbox.from_extents(x + extent.x0 * scale - stroke / 2,
                             y + extent.y0 * scale - stroke / 2,
                             x + extent.x1 * scale + stroke / 2,
                             y + extent.y1 * scale + stroke / 2)
            for x, y in positions]


def path_segments(path):
    """Flatten drawn subpaths without inventing closing chords on open arcs."""
    segments = []
    first = previous = None
    for vertex, code in path.iter_segments(curves=False, simplify=False):
        if code == MplPath.MOVETO:
            first = previous = vertex
        elif code == MplPath.LINETO:
            segments.append((previous, vertex))
            previous = vertex
        elif code == MplPath.CLOSEPOLY:
            segments.append((previous, first))
            previous = first
    return np.asarray(segments)


def path_clearance(first, second):
    """Minimum distance between actual line segments, including intersections."""
    a, b = path_segments(first), path_segments(second)
    r, s = a[:, 1] - a[:, 0], b[:, 1] - b[:, 0]

    def cross(x, y):
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

    denominator = cross(r[:, None, :], s[None, :, :])
    nonparallel = np.abs(denominator) > 1e-10
    displacement = b[None, :, 0, :] - a[:, None, 0, :]
    t = np.divide(cross(displacement, s[None, :, :]), denominator,
                  out=np.zeros_like(denominator), where=nonparallel)
    u = np.divide(cross(displacement, r[:, None, :]), denominator,
                  out=np.zeros_like(denominator), where=nonparallel)
    if np.any(nonparallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)):
        return 0.0

    def endpoint_distance(points, lines):
        delta = lines[:, 1] - lines[:, 0]
        offset = points[:, None, :] - lines[None, :, 0, :]
        fraction = np.clip((offset * delta[None, :, :]).sum(axis=-1)
                           / np.maximum((delta * delta).sum(axis=-1), 1e-20), 0, 1)
        return np.linalg.norm(offset - fraction[..., None] * delta[None, :, :], axis=-1).min()

    return min(endpoint_distance(a.reshape(-1, 2), b), endpoint_distance(b.reshape(-1, 2), a))


def thin_stations(points, limit=N_DISPLAY, mandatory=()):
    """Seeded grid-assisted minimum spacing, capped to retain density variation.

    Exhausting every grid cell would erase the real road/cluster pattern. Stop
    at 330 accepted positions; preserve the true nearest-neighbour pair first.
    """
    scaled = points * [COS_LAT, 1]
    cells, keep = {}, []
    order = list(mandatory) + list(np.random.default_rng(SEED).permutation(len(points)))
    for idx in order:
        if idx in keep:
            continue
        point = scaled[idx]
        cell = tuple(np.floor(point / POINT_SPACING).astype(int))
        nearby = (j for a in range(cell[0] - 1, cell[0] + 2)
                  for b in range(cell[1] - 1, cell[1] + 2)
                  for j in cells.get((a, b), ()))
        # Chebyshev separation protects the complete marker bounding boxes,
        # including the square test symbols and hollow-circle outline strokes.
        if any(np.max(np.abs(point - scaled[j])) < POINT_SPACING for j in nearby):
            continue
        keep.append(idx)
        cells.setdefault(cell, []).append(idx)
        if len(keep) == limit:
            break
    assert all(i in keep for i in mandatory)
    keep = np.asarray(sorted(keep))
    nn, _ = cKDTree(scaled[keep]).query(scaled[keep], k=2, p=np.inf)
    assert nn[:, 1].min() >= POINT_SPACING - 1e-10
    return keep


def load_patches(stations, cache=None):
    if cache is not None:
        with np.load(cache) as saved:
            patches = {name: saved[name] for name in
                       ["REF", "DEM", "Land cover", "Crust", "Sediment", "Moho"]}
            index = int(saved["station_index"])
            row, col = int(saved["row"]), int(saved["col"])
            assert np.array_equal(saved["station_xy"], stations[index])
    else:
        sys.path.insert(0, CNN_CODE)
        try:
            from data_loading import load_raster_data
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "The exact CNN loader requires netCDF4 and tifffile; see the "
                "temporary-dependency invocation in this script's docstring."
            ) from exc
        configs, _ = load_raster_data("fixed", "mode")
        ref, dem, lcv, crs, sed, moho = (
            np.asarray(np.ma.filled(c[1], np.nan), dtype=float) for c in configs
        )
        # Pick the most rugged patch among the 40 stations nearest 106 W, 39 N.
        distance = ((stations[:, 0] + 106) * np.cos(np.deg2rad(39))) ** 2
        distance += (stations[:, 1] - 39) ** 2
        candidates = np.argsort(distance)[:40]
        crops, roughness = [], []
        for i in candidates:
            lon, lat = stations[i]
            # Identical lower-bound/floor indexing to ChannelProcessor.make_slice.
            c = int(np.floor((lon - 0.3 + 112) * 120))
            r = int(np.floor((lat - 0.3 - 33) * 120))
            crops.append((r, c))
            roughness.append(np.std(dem[r:r + 72, c:c + 72]))
        chosen = int(np.argmax(roughness))
        index = int(candidates[chosen])
        row, col = crops[chosen]
        patches = {name: data[row:row + 72, col:col + 72].copy()
                   for name, data in zip(
                       ["REF", "DEM", "Land cover", "Crust", "Sediment", "Moho"],
                       [ref, dem, lcv, crs, sed, moho])}
    for name, patch in patches.items():
        assert patch.shape == (72, 72), (name, patch.shape)
        assert np.isfinite(patch).all(), name
    print(f"CNN patches: station {index} = ({stations[index, 0]:.5f}, "
          f"{stations[index, 1]:.5f}); rows {row}:{row + 72}, cols {col}:{col + 72}")
    print("Patch 2–98% stretches: " + "; ".join(
        f"{name} [{np.percentile(data, 2):.4f}, {np.percentile(data, 98):.4f}]"
        for name, data in patches.items()))
    return patches


class Figure:
    def __init__(self):
        plt.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 6.5,
            "mathtext.fontset": "dejavusans", "text.color": "black",
            "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
            "savefig.facecolor": "white", "axes.linewidth": 0.5,
        })
        self.fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=DPI)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        self.ax.set_axis_off()
        self.texts = []
        self.insets = []
        self.map_images = {}
        self.input_arrows = []
        self.junction_signs = []
        self.header_geometry = {}
        self.split_legend = []
        self.patch_labels = {}
        self.input_column = []
        self.distance_qa = {}

    def text(self, x, y, value, stage, size=6.5, bold=False, ha="left",
             color="black", rotation=0, owner=None, gap=None, axes=None, **kw):
        a = self.ax if axes is None else axes
        t = a.text(x, y, value, fontsize=size, fontweight="bold" if bold else "normal",
                   ha=ha, va="center", color=color, rotation=rotation,
                   linespacing=1.25, zorder=15, **kw)
        t._fig5_stage = stage
        t._fig5_owner = owner
        t._fig5_gap = gap
        self.texts.append(t)
        return t

    def width(self, value, size, bold=False):
        prop = FontProperties(family="DejaVu Sans", size=size,
                              weight="bold" if bold else "normal")
        pixels, _, _ = self.fig.canvas.get_renderer().get_text_width_height_descent(
            value, prop, ismath=False)
        return pixels * 25.4 / DPI

    def rect(self, x, y, w, h, fc="white", ec=GRID, lw=0.6, radius=1, zorder=1):
        patch = FancyBboxPatch((x, y), w, h,
                              boxstyle=f"round,pad=0,rounding_size={radius}",
                              facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
        self.ax.add_patch(patch)
        return patch

    def line(self, x0, y0, x1, y1, color=GRID, lw=0.6, ls="-", **kw):
        return self.ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls,
                            zorder=3, **kw)[0]

    def arrow(self, start, end, style="-|>", scale=6, path=None, **kw):
        args = {"path": path} if path is not None else {"posA": start, "posB": end}
        arrow = FancyArrowPatch(**args, arrowstyle=style, mutation_scale=scale,
                                lw=0.8, color=INK, shrinkA=0, shrinkB=0, zorder=8, **kw)
        self.ax.add_patch(arrow)
        return arrow

    def circular_arrow(self, start, end, side):
        """A circular-arc path (cubic circle approximation), not a free spline."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        chord = end - start
        midpoint = (start + end) / 2
        center = midpoint + side * np.array([-chord[1], chord[0]])
        radius = np.linalg.norm(start - center)
        angle0 = np.rad2deg(np.arctan2(*(start - center)[::-1]))
        angle1 = np.rad2deg(np.arctan2(*(end - center)[::-1]))
        delta = (angle1 - angle0 + 180) % 360 - 180
        if delta >= 0:
            unit = MplPath.arc(angle0, angle0 + delta)
        else:
            forward = MplPath.arc(angle0 + delta, angle0)
            codes = np.full(len(forward.vertices), MplPath.CURVE4, dtype=np.uint8)
            codes[0] = MplPath.MOVETO
            unit = MplPath(forward.vertices[::-1], codes)
        path = Affine2D().scale(radius).translate(*center).transform_path(unit)
        arrow = self.arrow(None, None, path=path)
        arrow._fig5_arc_geometry = (center, radius, np.deg2rad(angle0), np.deg2rad(delta))
        return arrow

    def inset(self, x, y, w, h, stage, name, frame=True):
        a = self.fig.add_axes([x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT])
        a.set_xticks([])
        a.set_yticks([])
        a.set_facecolor("white")
        for spine in a.spines.values():
            spine.set_visible(frame)
            spine.set_color(GRID)
            spine.set_linewidth(0.5)
        a._fig5_stage, a._fig5_name = stage, name
        self.insets.append(a)
        return a

    def stages(self):
        for key, (top, bottom) in STAGES.items():
            panel = self.rect(4, top, 172, bottom - top, CARD_BODY, BLUE, 0.6, 2, -10)
            strip = Rectangle((4, top), 172, 6, fc=TINTS[key], ec="none", zorder=-9)
            strip.set_clip_path(panel)
            self.ax.add_patch(strip)
            self.text(8, top + 3, f"({key})", key, 8, True)
            title = self.text(16, top + 3, TITLES[key], key, 8, True)
            width = self.width(SECTIONS[key], 6.5, True) + 2.5
            pill = self.rect(172 - width, top + 1.05, width, 3.9, NAVY, "none", 0, 1.2)
            self.header_geometry[key] = (title, pill)
            self.text(172 - width / 2, top + 3, SECTIONS[key], key, 6.5, True,
                      ha="center", color="white")
        labels = ["57,114 samples", "identical test points for all methods",
                  "LSC selected as residual predictor (IV-C)"]
        for left, right, label in zip("abc", "bcd", labels):
            bottom, top = STAGES[left][1], STAGES[right][0]
            start = 39.8 if left == "a" else bottom
            self.arrow((90, start), (90, top))
            self.text(93, (bottom + top) / 2, label, None, 6, gap=(bottom, top))

    def data_stage(self, raw_xy, patches):
        titles = [(14.5, "Observed gravity", "59,303 stations"),
                  (24.5, "Global gravity model", "EIGEN-6C4, d/o 2159"),
                  (34.5, "Terrain effect", "Classical RTM")]
        for y, title, subtitle in titles:
            self.text(21, y - 1.6, title, "a", 6.5, True)
            self.text(21, y + 1.7, subtitle, "a", 6)

        observed = self.inset(8, 10.15, 11, 8.7, "a", "observed stations")
        subset = np.random.default_rng(SEED).choice(len(raw_xy), 3000, replace=False)
        observed.scatter(*raw_xy[subset].T, s=0.075, c=NAVY, linewidths=0)
        observed.set(xlim=(-110, -102), ylim=(35, 40), aspect=1 / COS_LAT)

        globe = self.inset(8, 20.15, 11, 8.7, "a", "harmonic globe")
        gx, gy = np.meshgrid(np.linspace(-1, 1, 241), np.linspace(-1, 1, 241))
        rho = np.sqrt(gx ** 2 + gy ** 2)
        inside = rho <= 1
        safe_rho = np.maximum(rho, 1e-12)
        c = np.arcsin(np.minimum(rho, 1))
        phi0, lon0 = np.deg2rad([20, 30])
        lat = np.arcsin(np.clip(np.cos(c) * np.sin(phi0)
                               + gy * np.sin(c) * np.cos(phi0) / safe_rho, -1, 1))
        lon = lon0 + np.arctan2(gx * np.sin(c),
                               safe_rho * np.cos(phi0) * np.cos(c)
                               - gy * np.sin(phi0) * np.sin(c))
        # Re(Y_12^6), orthographically projected onto a true circular globe.
        normal = np.sqrt(25 / (4 * np.pi) * np.exp(gammaln(7) - gammaln(19)))
        harmonic = normal * lpmv(6, 12, np.sin(lat)) * np.cos(6 * lon)
        harmonic = np.ma.array(harmonic, mask=~inside)
        limit = np.max(np.abs(harmonic))
        globe.imshow(harmonic, origin="lower", extent=(-1, 1, -1, 1), cmap=DIV,
                     vmin=-limit, vmax=limit, alpha=0.65, interpolation="bilinear")
        globe.add_patch(Circle((0, 0), 1, fill=False, ec=GRID, lw=0.5))
        globe.set(xlim=(-1.32, 1.32), ylim=(-1.045, 1.045), aspect="equal")

        terrain = self.inset(8, 30.15, 11, 8.7, "a", "residual topography")
        x = np.linspace(0, 1, 250)
        h_ref = 0.40 + 0.065 * np.sin(2 * np.pi * (x - 0.1))
        h = (0.41 + 0.15 * np.sin(5.5 * np.pi * x) + 0.07 * np.sin(17 * np.pi * x)
             + 0.035 * np.sin(35 * np.pi * x) + 0.28 * np.exp(-((x - 0.53) / 0.2) ** 2))
        terrain.fill_between(x, h, h_ref, color=LIGHT)
        terrain.plot(x, h_ref, color=GRID, lw=0.65, ls=(0, (2.5, 1.8)))
        terrain.plot(x, h, color=NAVY, lw=0.65)
        station_x = 0.53
        terrain.plot(station_x, np.interp(station_x, x, h) + 0.065,
                     marker="^", ms=2.5, mfc=NAVY, mec=NAVY, mew=0.3)
        terrain.set(xlim=(0, 1), ylim=(0.04, 0.93))

        junction = Circle((61, 24.5), 2.3, fc="white", ec=INK, lw=0.7, zorder=9)
        self.ax.add_patch(junction)
        self.text(61, 24.5, "Σ", "a", 7, ha="center")
        # Angles use the conventional counter-clockwise, y-up definition.
        # All sign offsets use the same counter-clockwise normal to their arc.
        for yy, angle, side, sign in zip((14.5, 24.5, 34.5), (135, 180, 225),
                                         (1, -1, -1), ("+", "−", "−")):
            radians = np.deg2rad(angle)
            tip = np.array([61, 24.5]) + 2.3 * np.array([np.cos(radians), -np.sin(radians)])
            arrow = self.circular_arrow((50.3, yy), tip, side)
            self.input_arrows.append(arrow)
            center, radius, start, sweep = arrow._fig5_arc_geometry
            at = start + sweep - np.sign(sweep) * 2.5 / radius
            point = center + radius * np.array([np.cos(at), np.sin(at)])
            tangent = np.sign(sweep) * np.array([-np.sin(at), np.cos(at)])
            normal_ccw = np.array([tangent[1], -tangent[0]])
            sign_position = point + 1.2 * normal_ccw
            self.junction_signs.append(self.text(*sign_position, sign, "a", 7, ha="center"))
        self.arrow((63.3, 24.5), (70, 24.5))

        self.rect(70, 11, 40, 21, "white", BLUE, 0.8, 1.2)
        self.text(90, 14.5, "Residual gravity (label)", "a", 7, True, ha="center")
        self.text(90, 20.3,
                  r"$\delta g_{\mathrm{res}}=g_{\mathrm{obs}}-g_{\mathrm{GGM}}-\delta g_{\mathrm{RTM}}$",
                  "a", 6.5, ha="center")
        self.text(90, 25.5, "iterative 3σ rejection", "a", 6, ha="center")
        self.text(90, 29.4, "57,114 stations", "a", 6.5, True, ha="center")

        for i, name in enumerate(["DEM", "REF", "Land cover", "Crust", "Sediment", "Moho"]):
            xx, yy = 114 + (i % 3) * 11, 10.3 + (i // 3) * 13.7
            patch_ax = self.inset(xx, yy, 9, 9, "a", name + " patch")
            data = patches[name]
            lo, hi = np.percentile(data, [2, 98])
            # No histogram equalisation or artificial texture in the deep layers.
            if hi == lo:
                lo, hi = lo - 0.5, hi + 0.5
            patch_ax.imshow(data, origin="lower", cmap="Greys", vmin=lo, vmax=hi,
                            interpolation="nearest", extent=(0, 72, 0, 72))
            patch_ax.plot(36, 36, marker="+", ms=2.5, mew=0.6, color="black")
            self.patch_labels[name] = self.text(xx + 4.5, yy + 10.5, name, "a", 6,
                                                ha="center", owner=patch_ax)
        self.input_column = [
            self.text(149.2, 13.8, "Full CNN input", "a", 7, True),
            self.text(149.2, 18.3, "6 rasters → 13 channels", "a", 6.0),
            self.text(149.2, 22.8, "Land cover → 8 one-hot", "a", 6.0),
            self.text(149.2, 27.3, "72 × 72 px (0.6°)", "a", 6.5),
            self.text(149.2, 31.8, r"+ position $(\varphi,\lambda,h)$", "a", 6.5),
        ]

        self.rect(69, 35.6, 42, 4.2, "white", BLUE, 0.8, 1.1)
        self.text(90, 37.7, "Training samples (X, y)", "a", 6.5, True, ha="center")
        self.arrow((90, 32), (90, 35.6))
        # The vertical segment starts below the final row of channel labels.
        elbow = MplPath([(129.5, 35.8), (129.5, 37.7), (111, 37.7)],
                        [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO])
        self.arrow(None, None, path=elbow)

    def split_stage(self, stations):
        y = STAGES["b"][0] + 3
        legend = [("Train", BLUE, "o"), ("Validation", NAVY, "^"),
                  ("Test", ACCENT, "s"), ("Removed", GRID, "o")]
        title, pill = self.header_geometry["b"]
        title_right = title.get_window_extent(self.fig.canvas.get_renderer()).x1 * 25.4 / DPI
        free_right = pill.get_x()
        marker_width = (np.sqrt(7) + 0.55) * 25.4 / 72
        marker_text_gap, item_gap = 0.8, 4.0
        item_widths = [marker_width + marker_text_gap + self.width(label, 6)
                       for label, _, _ in legend]
        group_width = sum(item_widths) + item_gap * 3
        left = (title_right + free_right - group_width) / 2
        for (label, color, marker), item_width in zip(legend, item_widths):
            hollow = label == "Removed"
            symbol = self.ax.scatter(left + marker_width / 2, y, s=7, marker=marker,
                                     facecolors="none" if hollow else color,
                                     edgecolors=color, linewidths=0.55, zorder=15)
            label_artist = self.text(left + marker_width + marker_text_gap, y, label, "b", 6)
            self.split_legend.append((symbol, label_artist))
            left += item_width + item_gap

        # Block definitions apply to ALL cleaned stations, before display thinning.
        blocked_test = (-105.5, -104.75, 38.375, 39.125)
        blocked_buffer = (-105.8, -104.45, 38.075, 39.425)
        blocked_val = (-107, -106.25, 38.375, 39.125)
        b_test = in_box(stations, blocked_test)
        b_buffer = in_box(stations, blocked_buffer) & ~b_test
        b_val = in_box(stations, blocked_val) & ~b_buffer & ~b_test
        b_train = ~(b_test | b_buffer | b_val)
        min_buffer_distance = nearest_training(stations[b_test], stations[b_train])[0].min()
        assert min_buffer_distance >= 25.8

        # Preserve v6's exact station subset and assignments in the two unchanged
        # cards. Their original mandatory pair only determines display thinning;
        # the redesigned third card gets its own real-station subset below.
        distance_blocks = [(-106.5, -106, 38.5, 39),
                           (-106, -105.5, 38.5, 39),
                           (-105.5, -105, 38.5, 39)]
        d_test = np.logical_or.reduce([in_box(stations, b) for b in distance_blocks])
        d_val = in_box(stations, (-104, -103.5, 39, 39.5))
        d_train = ~(d_test | d_val)
        test_ids, train_ids = np.flatnonzero(d_test), np.flatnonzero(d_train)
        distances, neighbours = nearest_training(stations[test_ids], stations[train_ids])
        pair_in_window = in_box(stations[train_ids[neighbours]], WINDOW)
        chosen = np.argmax(np.where(pair_in_window, distances, -1))
        test_id, train_id = test_ids[chosen], train_ids[neighbours[chosen]]
        pair = stations[[test_id, train_id]]

        all_window_ids = np.flatnonzero(in_box(stations, WINDOW))
        lookup = {int(global_id): local_id for local_id, global_id in enumerate(all_window_ids)}
        display_local = thin_stations(stations[all_window_ids], mandatory=
                                      (lookup[int(test_id)], lookup[int(train_id)]))
        display_ids = all_window_ids[display_local]
        xy = stations[display_ids]
        assert 250 <= len(xy) <= 400

        # Exact 72:8:20 proportions to the nearest integer, deterministically shuffled.
        assignment = np.zeros(len(xy), dtype=int)
        shuffled = np.random.default_rng(SEED).permutation(len(xy))
        n_test, n_val = round(0.20 * len(xy)), round(0.08 * len(xy))
        assignment[shuffled[:n_test]] = 2
        assignment[shuffled[n_test:n_test + n_val]] = 1

        width = 41.4
        height = width / ((WINDOW[1] - WINDOW[0]) * COS_LAT / (WINDOW[3] - WINDOW[2]))
        map_top = 56.3
        cards = [(8, "Random split", "test points interleaved with training"),
                 (64, "Blocked split", "test blocks ≥ 25.8 km from training"),
                 (120, "Distance-resolved splits", r"block size 0.1°–1.0°, RMSE binned by $d$")]
        maps = []
        for x, title, concept in cards:
            self.rect(x, 52.4, 52, 25.0, "white", GRID, 0.6, 1.2)
            self.text(x + 26, 54.4, title, "b", 7, True, ha="center")
            a = self.inset(x + (52 - width) / 2, map_top, width, height,
                           "b", title + " map", frame=False)
            a.set(xlim=WINDOW[:2], ylim=WINDOW[2:], aspect=1 / COS_LAT)
            self.text(x + 26, 75.9, concept, "b", 6, ha="center", owner=a)
            maps.append(a)

        def dots(a, indices, color, marker="o", hollow=False, coordinates=xy):
            if np.any(indices):
                a.scatter(*coordinates[indices].T, s=3.4, marker=marker,
                          facecolors="none" if hollow else color,
                          edgecolors=color if hollow or marker == "s" else "none",
                          linewidths=0.4 if hollow else 0.15, zorder=4)

        for k, color, marker in [(0, BLUE, "o"), (1, NAVY, "^"), (2, ACCENT, "s")]:
            dots(maps[0], assignment == k, color, marker)

        def region(a, bounds, fc, ec="none", lw=0):
            x0, x1, y0, y1 = bounds
            a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                  fc=fc, ec=ec, lw=lw, zorder=1.5))

        def grid(a, dx, lon0, lat0):
            for lon in np.arange(lon0, WINDOW[1] + dx, dx):
                a.axvline(lon, color=GRID, lw=0.4, zorder=1)
            for lat in np.arange(lat0, WINDOW[3] + dx, dx):
                a.axhline(lat, color=GRID, lw=0.4, zorder=1)

        region(maps[1], blocked_buffer, BUFFER_GRAY)
        grid(maps[1], 0.75, -107, 37.625)
        region(maps[1], blocked_test, PALE_ACCENT, ACCENT, 0.6)
        dots(maps[1], b_train[display_ids], BLUE)
        dots(maps[1], b_val[display_ids], NAVY, "^")
        dots(maps[1], b_buffer[display_ids], GRID, hollow=True)
        dots(maps[1], b_test[display_ids], ACCENT, "s")

        self.distance_card(maps[2], stations, dots, region, width)
        print(f"Spatial maps: window {WINDOW}; {len(all_window_ids):,} actual stations; "
              f"first two cards retain v6's {len(xy)} stations, spacing ≥ {POINT_SPACING}° projected")
        print(f"Random display counts (train/validation/test): "
              f"{np.bincount(assignment, minlength=3).tolist()}; seed {SEED}")
        print(f"Blocked split: 0.75° test block + 0.3° buffer; actual minimum "
              f"test-to-training distance = {min_buffer_distance:.3f} km")

    def distance_card(self, a, stations, dots, region, map_width):
        """Three block sizes, measured nearest-training distances, readable arrow."""
        blocks = [(-106.55, -106.30, 38.625, 38.875),
                  (-105.95, -105.45, 38.50, 39.00),
                  (-104.65, -103.65, 38.25, 39.25)]
        val_blocks = [(-107.0, -106.5, 39.0, 39.5),
                      (-103.4, -102.9, 38.25, 38.75)]
        block_masks = [in_box(stations, bounds) for bounds in blocks]
        test = np.logical_or.reduce(block_masks)
        val = np.logical_or.reduce([in_box(stations, bounds) for bounds in val_blocks]) & ~test
        train = ~(test | val)
        test_ids, train_ids = np.flatnonzero(test), np.flatnonzero(train)
        distances, nearest = nearest_training(stations[test_ids], stations[train_ids])
        distance_by_station = np.full(len(stations), np.nan)
        distance_by_station[test_ids] = distances
        nearest_by_station = np.full(len(stations), -1, dtype=int)
        nearest_by_station[test_ids] = train_ids[nearest]
        bins = np.full(len(stations), -1, dtype=int)
        bins[test_ids] = np.where(distances < 5, 0, np.where(distances <= 15, 1, 2))

        # The most interior REAL test station in the 1-degree block, measured
        # against its geographic edges; find its nearest training station among
        # ALL cleaned stations outside the three test blocks, before thinning.
        large_ids = np.flatnonzero(block_masks[-1])
        depths = block_depth(stations[large_ids], blocks[-1])
        test_id = int(large_ids[np.argmax(depths)])
        train_id = int(nearest_by_station[test_id])
        pair = stations[[test_id, train_id]]
        assert in_box(pair, WINDOW).all()
        label_position = np.array([blocks[-1][0] - 0.22, pair[1, 1] + 0.18])

        # Thin around a narrow arrow corridor and the external d-label so that
        # neither is buried by markers. No coordinates are moved or fabricated.
        mm_per_degree = map_width / ((WINDOW[1] - WINDOW[0]) * COS_LAT)
        screen = stations * [COS_LAT, 1] * mm_per_degree
        pair_screen = pair * [COS_LAT, 1] * mm_per_degree
        vector = pair_screen[1] - pair_screen[0]
        projection = np.clip((screen - pair_screen[0]) @ vector / (vector @ vector), 0, 1)
        corridor_distance = np.linalg.norm(screen - (pair_screen[0] + projection[:, None] * vector), axis=1)
        label_screen = label_position * [COS_LAT, 1] * mm_per_degree
        near_label = ((np.abs(screen[:, 0] - label_screen[0]) < 1.75)
                      & (np.abs(screen[:, 1] - label_screen[1]) < 2.0))
        allowed = in_box(stations, WINDOW) & ~near_label & (corridor_distance >= 0.90)
        allowed[[test_id, train_id]] = True

        # Retain at least one well-spaced representative of each available
        # distance class in each block, so the smallest block is not empty merely
        # because of the global display thinning. All representatives are real.
        mandatory_ids = [test_id, train_id]
        scaled = stations * [COS_LAT, 1]
        for block, mask in zip(blocks, block_masks):
            for distance_bin in range(3):
                if any(mask[i] and bins[i] == distance_bin for i in mandatory_ids):
                    continue
                candidates = np.flatnonzero(mask & allowed & (bins == distance_bin))
                candidates = candidates[np.argsort(-block_depth(stations[candidates], block))]
                for idx in candidates:
                    if all(np.max(np.abs(scaled[idx] - scaled[j])) >= POINT_SPACING
                           for j in mandatory_ids):
                        mandatory_ids.append(int(idx))
                        break
        candidates = np.flatnonzero(allowed)
        lookup = {int(idx): j for j, idx in enumerate(candidates)}
        displayed = candidates[thin_stations(stations[candidates],
                                             mandatory=tuple(lookup[idx] for idx in mandatory_ids))]
        coordinates = stations[displayed]
        assert 250 <= len(displayed) <= 400
        for block in blocks:
            region(a, block, PALE_ACCENT, ACCENT, 0.6)
        dots(a, train[displayed], BLUE, coordinates=coordinates)
        dots(a, val[displayed], NAVY, "^", coordinates=coordinates)
        for category, color in enumerate(DISTANCE_RAMP):
            dots(a, bins[displayed] == category, color, "s", coordinates=coordinates)
        arrow = FancyArrowPatch(tuple(pair[0]), tuple(pair[1]), arrowstyle="<->",
                                mutation_scale=6.2, lw=0.8, color=INK,
                                shrinkA=0, shrinkB=0, zorder=8)
        arrow.set_path_effects([path_effects.withStroke(linewidth=1.8, foreground="white")])
        a.add_patch(arrow)
        distance_label = self.text(*label_position, r"$d$", "b", 7, ha="center", axes=a, owner=a)
        distance_label.set_path_effects([path_effects.withStroke(linewidth=1.1, foreground="white")])
        length_mm = float(np.linalg.norm(vector))
        assert length_mm >= 4.0
        self.distance_qa = dict(axes=a, blocks=blocks, label=distance_label,
                                stations=stations, test_mask=test, train_mask=train, large_ids=large_ids,
                                pair_ids=(test_id, train_id), pair=pair, arrow=arrow,
                                displayed_ids=displayed, depth=float(depths.max()),
                                distance=float(distance_by_station[test_id]), length=length_mm,
                                bins=bins[displayed], distances=distance_by_station[displayed])
        print(f"Distance card: blocks 0.25°, 0.5°, 1.0°; {len(displayed)} real displayed stations; "
              f"distance-bin counts <5 / 5–15 / >15 km = "
              f"{[int(np.sum(bins[displayed] == k)) for k in range(3)]}")
        print(f"Distance arrow: {pair[0].tolist()} -> true nearest training {pair[1].tolist()}, "
              f"d = {distance_by_station[test_id]:.3f} km; length {length_mm:.2f} mm; "
              f"largest-block interior depth {depths.max():.3f} km")
        print("Optional ramp key omitted: retain a clear map, external d label, and 6 pt concept line.")

    def evaluation_stage(self):
        modules = [(8, 48, "IV-B", "Ablation"), (49, 90, "IV-C", "Benchmark"),
                   (91, 131, "IV-C", "Accuracy vs. distance"),
                   (132, 172, "IV-D", "Uncertainty")]
        for x0, x1, section, title in modules:
            pill_width = self.width(section, 6, True) + 1.4
            title_width = self.width(title, 7, True)
            start = (x0 + x1 - pill_width - 0.8 - title_width) / 2
            if title == "Accuracy vs. distance":
                # Centre the visible text span (the pill has 0.7 mm left padding)
                # to clear both module dividers by more than 2 mm.
                start -= 0.35
            self.rect(start, 90.15, pill_width, 3.7, NAVY, "none", 0, 1)
            self.text(start + pill_width / 2, 92, section, "c", 6, True,
                      ha="center", color="white")
            self.text(start + pill_width + 0.8, 92, title, "c", 7, True)
        for x in (48.5, 90.5, 131.5):
            self.line(x, 90.1, x, 113, GRID, 0.45)

        # IV-B: the manuscript's cumulative A–E inclusion ladder (left card [8, 48]).
        dx_abl = -41.5
        for j, name in enumerate(["Position", "DEM", "REF", "Land cover", "CRUST1.0"]):
            y = 98.4 + j * 2.5
            self.text(64.2 + dx_abl, y, name, "c", 6, ha="right")
            for i in range(5):
                self.ax.add_patch(Rectangle((66 + dx_abl + 4.25 * i, y - 0.86), 3.4, 1.72,
                                            fc=BLUE if j <= i else "white", ec=GRID,
                                            lw=0.35, zorder=3))
        for i, name in enumerate("ABCDE"):
            self.text(67.7 + dx_abl + 4.25 * i, 95.8, name, "c", 6, ha="center")
        self.text(69.5 + dx_abl, 111.8, "input ladder A–E + leave-one-out", "c", 6, ha="center")

        # IV-C: one common comparison, without invented benchmark scores (card 2 [49, 90]).
        dx_ben = 41.5
        self.rect(9 + dx_ben, 101, 11.3, 3.7, NAVY, "none", 0, 0.8)
        self.text(14.65 + dx_ben, 102.85, "CNN", "c", 6.5, True, ha="center", color="white")
        self.arrow((20.3 + dx_ben, 102.85), (25.7 + dx_ben, 102.85), scale=5)
        self.text(23 + dx_ben, 99.85, "vs.", "c", 6, ha="center")
        self.line(26.2 + dx_ben, 98.15, 26.2 + dx_ben, 107.55, INK, 0.6)
        for y, label in [(96.3, "LSC"), (101.0, "kNN (IDW)"), (105.7, "Constant mean")]:
            self.line(26.2 + dx_ben, y + 1.85, 28 + dx_ben, y + 1.85, INK, 0.6)
            self.rect(28 + dx_ben, y, 19, 3.7, "white", BLUE, 0.6, 0.8)
            self.text(37.5 + dx_ben, y + 1.85, label, "c", 6.5, ha="center")
        self.text(28 + dx_ben, 111.8, "same test points, RMSE/R²", "c", 6, ha="center")

        # IV-D: deliberately equal schematic levels, with one CI per bin above 0% baseline.
        x0, x1, top, bottom = 98.5, 129.5, 97.6, 107.2
        for i in range(5):
            left, right = x0 + i * (x1 - x0) / 5, x0 + (i + 1) * (x1 - x0) / 5
            if i % 2 == 0:
                self.ax.add_patch(Rectangle((left, top), right - left, bottom - top,
                                            fc=TINTS["a"], ec="none", zorder=1))
            xx = (left + right) / 2
            self.line(xx, 100.3, xx, 102.1, BLUE, 0.65)
            self.line(xx - 0.65, 100.3, xx + 0.65, 100.3, BLUE, 0.65)
            self.line(xx - 0.65, 102.1, xx + 0.65, 102.1, BLUE, 0.65)
            self.ax.scatter(xx, 101.2, s=4, c=BLUE, zorder=6)
        self.line(x0, 104.7, x1, 104.7, INK, 0.65, (0, (3, 2)))
        self.text(114, 106.0, "constant baseline (0%)", "c", 6, ha="center")
        self.line(x0, top, x0, bottom, INK, 0.6)
        self.line(x0, bottom, x1, bottom, INK, 0.6)
        self.text(94.1, 102.8, "ΔRMSE (%)", "c", 6, rotation=90, ha="center")
        self.text(114, 109.1, r"$d$ (km)", "c", 6, ha="center")
        self.text(111, 111.8, "95% cluster-bootstrap CI", "c", 6, ha="center")

        # IV-E: legible dropout nodes and a separate predictive distribution.
        layers = [[(134.3, y) for y in (99.1, 102.7, 106.3)],
                  [(139.0, y) for y in (99.1, 102.7, 106.3)],
                  [(143.7, y) for y in (100.9, 104.5)]]
        for left, right in zip(layers[:-1], layers[1:]):
            for a, b in itertools.product(left, right):
                self.line(*a, *b, BLUE, 0.35, alpha=0.7)
        for layer_index, layer in enumerate(layers):
            for node_index, (xx, yy) in enumerate(layer):
                dropped = (layer_index, node_index) in {(1, 0), (1, 2)}
                self.ax.add_patch(Circle((xx, yy), 0.85,
                                         fc="white" if dropped else LIGHT,
                                         ec=BLUE, lw=0.5, zorder=7))
                if dropped:
                    self.line(xx - 0.48, yy - 0.48, xx + 0.48, yy + 0.48, INK, 0.65).set_zorder(8)
                    self.line(xx - 0.48, yy + 0.48, xx + 0.48, yy - 0.48, INK, 0.65).set_zorder(8)
        self.text(150.2, 97.4, "× T = 100", "c", 6, ha="center")
        self.arrow((145.0, 102.7), (153.5, 102.7), scale=5.5)
        mu, sigma, base = 163.4, 3.3, 107.35
        xx = np.linspace(154.7, 172.1, 300)
        yy = base - 6.7 * np.exp(-0.5 * ((xx - mu) / sigma) ** 2)
        included = np.abs(xx - mu) <= sigma
        self.ax.fill_between(xx, yy, base, where=included, color=LIGHT, zorder=2)
        self.ax.plot(xx, yy, color=BLUE, lw=0.8, zorder=4)
        self.line(xx[0], base, xx[-1], base, INK, 0.55)
        for xpos, label in [(mu - sigma, r"$-\sigma$"), (mu, r"$\mu$"),
                            (mu + sigma, r"$+\sigma$")]:
            self.line(xpos, base, xpos, base + 0.65, INK, 0.5)
            self.text(xpos, 109.3, label, "c", 6, ha="center")
        self.text(153.8, 111.8, "MC dropout, σ′ = τσ (τ: validation)",
                  "c", 6, ha="center")

    def restoration_stage(self, data):
        shared = np.percentile(np.abs(data["dg"]), 99)
        terrain_limit = np.percentile(np.abs(data["rtm_dnn"]), 99)
        residual = Normalize(*np.percentile(data["res_lsc"], [2, 98]))
        common = Normalize(-shared, shared)
        terrain = Normalize(-terrain_limit, terrain_limit)
        map_height = 19.1
        map_width = map_height * 8 * COS_LAT / 5
        centers = np.linspace(26.5, 153.5, 4)
        entries = [("res_lsc", "LSC residual", SEQ, residual),
                   ("dg_ggm", "EIGEN-6C4 − γ", DIV, common),
                   ("rtm_dnn", "DNN-RTM", DIV, terrain),
                   ("dg", "Gravity disturbance δg", DIV, common)]
        for center, (key, title, cmap, norm) in zip(centers, entries):
            a = self.inset(center - map_width / 2, 126.7, map_width, map_height,
                           "d", key + " map")
            im = a.imshow(data[key], origin="lower", extent=(-110, -102, 35, 40),
                          aspect=1 / COS_LAT, interpolation="nearest", cmap=cmap, norm=norm)
            self.map_images[key] = im
            self.text(center, 125.2, title, "d", 6.5, key == "dg", ha="center", owner=a)
        for xx, operator in zip((centers[:-1] + centers[1:]) / 2, ["+", "+", "="]):
            self.text(xx, 136.25, operator, "d", 10, ha="center")
        self.text(centers[0], 147.4, "57,114 stations", "d", 6, ha="center")
        self.text(centers[-1], 147.4, "30″ grid, 576,000 nodes", "d", 6, ha="center")
        assert self.map_images["dg_ggm"].norm is self.map_images["dg"].norm
        for key, image in self.map_images.items():
            assert image.get_array().shape == (600, 960)
            assert image.origin == "lower"
        print(f"Restoration maps: {map_width:.2f} × {map_height:.2f} mm, geographic aspect; "
              f"GGM/dg shared limits ±{shared:.5f}; RTM ±{terrain_limit:.5f}")

    def qa(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        # Enumerate all rendered Text artists, including inset text; do not just
        # check a manually selected list or exempt legends/math annotations.
        texts = [t for t in self.fig.findobj(match=Text)
                 if t.get_visible() and t.get_text().strip()]
        assert set(texts) == set(self.texts), "Unregistered visible text"
        boxes = {t: t.get_window_extent(renderer) for t in texts}
        mm = 25.4 / DPI
        failures = []

        def overlap(a, b):
            return min(a.x1, b.x1) - max(a.x0, b.x0) > 1e-6 and \
                min(a.y1, b.y1) - max(a.y0, b.y0) > 1e-6

        text_overlaps = [(a.get_text(), b.get_text()) for a, b in itertools.combinations(texts, 2)
                         if overlap(boxes[a], boxes[b])]
        if text_overlaps:
            failures.append(f"Overlapping text: {text_overlaps}")
        clearances, gap_clearances, font_sizes = [], [], []
        for t, box in boxes.items():
            x0, x1 = box.x0 * mm, box.x1 * mm
            y0, y1 = HEIGHT - box.y1 * mm, HEIGHT - box.y0 * mm
            font_sizes.append(t.get_fontsize())
            if t.get_fontsize() < 6:
                failures.append(f"Font below 6 pt: {t.get_text()}")
            if t._fig5_stage is not None:
                top, bottom = STAGES[t._fig5_stage]
                clearance = min(x0 - 4, 176 - x1, y0 - top, bottom - y1)
                clearances.append(clearance)
                if clearance < 1 - 1e-6:
                    failures.append(f"Stage padding {clearance:.3f} mm: {t.get_text()}")
            else:
                assert t._fig5_gap is not None
                top, bottom = t._fig5_gap
                clearance = min(y0 - top, bottom - y1)
                gap_clearances.append(clearance)
                if clearance < 0.5 or x0 < 92 or x1 > 175:
                    failures.append(f"Connector label outside its lane: {t.get_text()}")

        axes_overlaps = []
        for t, box in boxes.items():
            for a in self.insets:
                if a is not t._fig5_owner and overlap(box, a.get_window_extent(renderer)):
                    axes_overlaps.append((t.get_text(), a._fig5_name))
        if axes_overlaps:
            failures.append(f"Text overlaps unrelated inset axes: {axes_overlaps}")
        sign_collisions, sign_ink_clearances = [], []
        for sign in self.junction_signs:
            # Text bboxes include blank font ascent/descent. Check actual glyph
            # outlines against drawn arc/arrowhead subpaths, with stroke padding.
            # Path.intersects_bbox can implicitly close an open arc and report a
            # fictitious collision with its closing chord.
            _, layout, _ = sign._get_layout(renderer)
            baseline = sign.get_transform().transform(sign.get_position()) + np.array(layout[0][2:])
            glyph = TextPath((0, 0), sign.get_text(), size=sign.get_fontsize(),
                             prop=sign.get_fontproperties())
            glyph = Affine2D().scale(DPI / 72).translate(*baseline).transform_path(glyph)
            for arrow in self.input_arrows:
                arrow_path = arrow.get_transform().transform_path(arrow.get_path())
                clearance = path_clearance(glyph, arrow_path) * mm \
                    - arrow.get_linewidth() * 25.4 / 72 / 2
                sign_ink_clearances.append(clearance)
                if clearance < 0.1:
                    sign_collisions.append(sign.get_text())
        if sign_collisions:
            failures.append(f"Junction signs touch input arcs: {sign_collisions}")
        # Check the actual centreline geometry, not arbitrary artist bounds.
        centerlines = []
        entry_angles = []
        for arrow in self.input_arrows:
            center, radius, start, sweep = arrow._fig5_arc_geometry
            angles = np.linspace(start, start + sweep, 4001)
            curve = center + radius * np.column_stack([np.cos(angles), np.sin(angles)])
            centerlines.append(curve)
            tip = curve[-1]
            entry_angles.append(np.rad2deg(np.arctan2(24.5 - tip[1], tip[0] - 61)) % 360)
            assert np.isclose(np.linalg.norm(tip - [61, 24.5]), 2.3)
        assert np.allclose(entry_angles, [135, 180, 225])
        sign_ratios = []
        for i, sign in enumerate(self.junction_signs):
            distances = [np.linalg.norm(curve - sign.get_position(), axis=1).min()
                         for curve in centerlines]
            ratio = distances[i] / min(d for j, d in enumerate(distances) if i != j)
            sign_ratios.append(ratio)
            if ratio >= 0.6:
                failures.append(f"Ambiguous sign {i}: own/other arc distance ratio {ratio:.4f}")
            if boxes[sign].x1 * mm >= 61:
                failures.append(f"Sign extends to the right half of the summation circle: {i}")

        legend_boxes = [Bbox.union([marker_bboxes(symbol)[0], boxes[label]])
                        for symbol, label in self.split_legend]
        legend_gaps = [(right.x0 - left.x1) * mm
                       for left, right in zip(legend_boxes[:-1], legend_boxes[1:])]
        title, pill = self.header_geometry["b"]
        free_center = (boxes[title].x1 * mm + pill.get_x()) / 2
        legend_center = (legend_boxes[0].x0 + legend_boxes[-1].x1) * mm / 2
        legend_center_error = abs(legend_center - free_center)
        if not np.allclose(legend_gaps, 4, atol=0.01) or legend_center_error > 0.01:
            failures.append(f"Legend spacing/centring: gaps {legend_gaps}, error {legend_center_error}")

        module_clearances = []
        for t, box in boxes.items():
            if t._fig5_stage != "c":
                continue
            anchor = t.get_transform().transform(t.get_position())
            if HEIGHT - anchor[1] * mm < 90:
                continue  # The stage header spans all four modules.
            edges = [4, 48.5, 90.5, 131.5, 176]
            index = np.searchsorted(edges, anchor[0] * mm) - 1
            clearance = min(box.x0 * mm - edges[index], edges[index + 1] - box.x1 * mm)
            module_clearances.append(clearance)
            if clearance < 2 - 1e-6:
                failures.append(f"Module divider/card-edge clearance {clearance:.3f} mm: {t.get_text()}")
        input_clearance = min(boxes[t].x0 for t in self.input_column) * mm \
            - boxes[self.patch_labels["Land cover"]].x1 * mm
        if input_clearance < 2.5:
            failures.append(f"Land-cover/right-column clearance {input_clearance:.3f} mm")

        marker_collisions = []
        all_marker_boxes = {}
        for a in self.insets:
            if a._fig5_stage != "b":
                continue
            marker_boxes = []
            for collection in a.collections:
                marker_boxes.extend(marker_bboxes(collection))
            all_marker_boxes[a] = marker_boxes
            count = sum(overlap(a, b) for a, b in itertools.combinations(marker_boxes, 2))
            if count:
                marker_collisions.append((a._fig5_name, count))
        if marker_collisions:
            failures.append(f"Station marker bboxes overlap: {marker_collisions}")

        dq = self.distance_qa
        distance_axes, label_box = dq["axes"], boxes[dq["label"]]
        assert not distance_axes.lines, "Distance card must have no block grid lines"
        for block, size in zip(dq["blocks"], [0.25, 0.5, 1.0]):
            assert np.allclose([block[1] - block[0], block[3] - block[2]], size)
            block_box = Bbox.from_extents(block[0], block[2], block[1], block[3])
            block_box = block_box.transformed(distance_axes.transData)
            if overlap(label_box, block_box):
                failures.append("Distance label is not wholly outside the test blocks")
        assert all(left[1] < right[0] for left, right in zip(dq["blocks"][:-1], dq["blocks"][1:]))
        distance_label_collisions = sum(overlap(label_box.padded(0.15 / mm), box)
                                        for box in all_marker_boxes[distance_axes])
        if distance_label_collisions:
            failures.append(f"Distance label overlaps {distance_label_collisions} station markers")
        test_id, train_id = dq["pair_ids"]
        train_ids = np.flatnonzero(dq["train_mask"])
        measured, nearest = nearest_training(dq["stations"][[test_id]], dq["stations"][train_ids])
        assert train_id == train_ids[nearest[0]], "Arrow misses the true nearest training station"
        assert np.isclose(measured[0], dq["distance"])
        depths = block_depth(dq["stations"][dq["large_ids"]], dq["blocks"][-1])
        assert test_id == dq["large_ids"][np.argmax(depths)], "Arrow must start at the most interior test station"
        expected_bins = np.where(dq["distances"] < 5, 0, np.where(dq["distances"] <= 15, 1, 2))
        is_test = dq["bins"] >= 0
        assert np.array_equal(expected_bins[is_test], dq["bins"][is_test])
        arrow_path = dq["arrow"].get_transform().transform_path(dq["arrow"].get_path())
        pair_pixels = distance_axes.transData.transform(dq["pair"])
        arrow_marker_collisions = 0
        for box in all_marker_boxes[distance_axes]:
            center = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])
            if np.min(np.linalg.norm(pair_pixels - center, axis=1)) < 0.01:
                continue  # The two intended endpoint markers.
            if arrow_path.intersects_bbox(box.padded(0.15 / mm), filled=False):
                arrow_marker_collisions += 1
        if arrow_marker_collisions:
            failures.append(f"Distance arrow intersects {arrow_marker_collisions} other markers")
        if any(t.get_text() == "RMSE binned by distance d" for t in texts):
            failures.append("A distance symbol remains upright outside math mode")
        assert len(gap_clearances) == 3
        gaps = [STAGES[b][0] - STAGES[a][1] for a, b in zip("abc", "bcd")]
        assert np.allclose(gaps, [4, 4, 4])
        assert np.allclose(self.fig.get_size_inches() * 25.4, [180, 150])
        print(f"QA: {len(texts)} visible Text bboxes; {len(text_overlaps)} text/text overlaps; "
              f"{len(axes_overlaps)} unrelated text/inset overlaps")
        print(f"QA: font minimum {min(font_sizes):g} pt; {len(clearances)} stage labels, "
              f"minimum padding {min(clearances):.3f} mm (required ≥ 1 mm)")
        print(f"QA: 3 specified gap labels checked separately, minimum lane clearance "
              f"{min(gap_clearances):.3f} mm; stage gaps {gaps} mm")
        print(f"QA: {len(sign_collisions)} summation-sign/input-arc collisions; "
              f"minimum ink/stroke clearance {min(sign_ink_clearances):.3f} mm")
        print(f"QA: entry angles {np.round(entry_angles, 3).tolist()}°; sign own/other arc ratios "
              f"{np.round(sign_ratios, 4).tolist()} (all < 0.6)")
        print(f"QA: legend item gaps {np.round(legend_gaps, 4).tolist()} mm; "
              f"group-centre error {legend_center_error:.5f} mm")
        print(f"QA: module label/divider/card-edge minimum clearance {min(module_clearances):.3f} mm; "
              f"Land-cover/input-column clearance {input_clearance:.3f} mm")
        print(f"QA: {len(marker_collisions)} split maps with overlapping station-marker bboxes")
        print(f"QA: distance card has no grid; three non-overlapping prescribed block sizes; "
              f"true-nearest arrow {dq['length']:.3f} mm, {dq['distance']:.3f} km; "
              f"{distance_label_collisions} d-label/marker overlaps; "
              f"{arrow_marker_collisions} arrow/non-endpoint-marker intersections")
        print("QA: canvas 180 × 150 mm; DejaVu Sans/dejavusans; PNG at 400 dpi")
        if failures:
            draft = Path(tempfile.gettempdir()) / "fig5_v7_qa_draft.png"
            self.fig.savefig(draft, dpi=DPI, facecolor="white")
            print(f"Failed-QA diagnostic render: {draft}")
            raise AssertionError("\n".join(failures))
        print("QA PASS: all stage-text and inset checks passed; connector-lane interpretation as documented.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-cache", type=Path,
                        help="temporary six-raster crop cache; omitted for a full source-data rebuild")
    args = parser.parse_args()
    with np.load(ROOT / "lsc_stations_alldata.npz") as cleaned:
        stations = np.column_stack([cleaned["longitude"], cleaned["latitude"]])
    assert stations.shape == (57114, 2)
    raw = np.loadtxt(RAW_STATIONS, usecols=(0, 1))
    assert raw.shape == (59303, 2)
    raw_xy = np.column_stack([raw[:, 1] - 360, raw[:, 0]])
    with np.load(ROOT / "restored_grid.npz") as restored:
        data = {key: restored[key] for key in ["res_lsc", "dg_ggm", "rtm_dnn", "dg"]}
    # Float32 restoration products have rounding at roughly 1.5e-5 mGal.
    assert np.allclose(data["dg"], data["res_lsc"] + data["dg_ggm"] + data["rtm_dnn"],
                       atol=3e-5, rtol=1e-6)
    patches = load_patches(stations, args.patch_cache)
    figure = Figure()
    figure.stages()
    figure.data_stage(raw_xy, patches)
    figure.split_stage(stations)
    figure.evaluation_stage()
    figure.restoration_stage(data)
    figure.qa()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.fig.savefig(OUTPUT, dpi=DPI, facecolor="white")
    figure.fig.savefig(OUTPUT.with_suffix(".pdf"), dpi=DPI, facecolor="white")
    plt.close(figure.fig)
    from PIL import Image
    with Image.open(OUTPUT) as image:
        assert image.format == "PNG"
        assert np.allclose(image.info["dpi"], (400, 400), atol=0.01)
        assert abs(image.width - WIDTH / 25.4 * DPI) < 1
        assert abs(image.height - HEIGHT / 25.4 * DPI) < 1
        print(f"PNG verified: {image.width} × {image.height} pixels, {image.info['dpi']} dpi")
    print(OUTPUT)


if __name__ == "__main__":
    main()
