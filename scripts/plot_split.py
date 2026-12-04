"""Plot the regions and train/val/test split stored in a ``split.yml``.

The split file is written by ``scripts/select_split_gui.py`` and stores 0-based,
inclusive index ranges per region (indices follow the sorted ``meta/*.yml`` file
order). This script maps those indices back to latitude/longitude, colours the
points by split (or by region), and writes a static interactive plotly HTML with
an OpenStreetMap basemap plus a PNG snapshot next to it. Pass ``--map-style none``
for the plain latitude/longitude axes (useful offline).


    python scripts/plot_split.py
    python scripts/plot_split.py --split datasetx/<route>/split.yml --open
    python scripts/plot_split.py --map-style carto-positron --no-png
"""

import argparse
import math
from pathlib import Path
import sys
import webbrowser

import plotly.graph_objects as go
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SPLIT_ORDER = ("train", "val", "test")
SPLIT_COLORS = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}
SPLIT_SYMBOLS = {"train": "circle", "val": "diamond", "test": "square"}
# Map markers use Maki icon names; "diamond" is not one of them.
MAP_SYMBOLS = {"train": "circle", "val": "triangle", "test": "square"}
MAP_STYLES = ("open-street-map", "carto-positron", "carto-darkmatter", "none")
DEFAULT_MAP_STYLE = "open-street-map"
PNG_WIDTH, PNG_HEIGHT = 1400, 950
PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def _load_config():
    """Import the repo config lazily so explicit --split works without it."""
    from config import GlobalConfig

    return GlobalConfig()


def _default_split_path(cfg):
    """``<datadir>/<select_route>/split.yml`` when exactly one route is selected."""
    selected = list(cfg.select_route)
    if len(selected) == 1:
        return Path(cfg.datadir) / selected[0] / "split.yml"
    return None


def _available_splits(cfg):
    datadir = Path(cfg.datadir)
    if not datadir.is_dir():
        return []
    return sorted(datadir.glob("*/split.yml"))


def load_meta_points(meta_dir):
    """Return ``[{index, filename, lat, lon}]`` from sorted ``*.yml`` files.

    ``index`` is 1-based over *all* sorted files (invalid entries still consume an
    index), so the 0-based index in ``split.yml`` is ``index - 1``.
    """
    points = []
    for index, yml_file in enumerate(sorted(Path(meta_dir).glob("*.yml")), start=1):
        try:
            with open(yml_file, "r") as handle:
                data = yaml.safe_load(handle)
        except yaml.YAMLError:
            continue
        latlon = data.get("global_position_latlon") if isinstance(data, dict) else None
        if not latlon or len(latlon) != 2:
            continue
        points.append({
            "index": index,
            "filename": yml_file.name,
            "lat": float(latlon[0]),
            "lon": float(latlon[1]),
        })
    return points


def load_split(split_path):
    with open(split_path, "r") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{split_path} is not a valid split file")
    return data


def expand_ranges(ranges):
    """Expand inclusive 0-based ``[[start, end], ...]`` into a set of indices."""
    indices = set()
    for bounds in ranges or []:
        start, end = int(bounds[0]), int(bounds[1])
        indices.update(range(start, end + 1))
    return indices


def collect_split(split_data):
    """Build per ``(region, split)`` index sets and validate the file.

    Returns ``(members, region_ids, region_meta, warnings)``.
    """
    regions = split_data.get("regions") or []
    n_regions = len(regions)
    if n_regions == 0:
        n_regions = max((len(split_data.get(name) or []) for name in SPLIT_ORDER), default=0)

    region_ids, region_meta = [], {}
    for position in range(n_regions):
        summary = regions[position] if position < len(regions) and isinstance(regions[position], dict) else {}
        region_id = summary.get("id", position + 1)
        region_ids.append(region_id)
        region_meta[region_id] = summary

    members = {}
    warnings = []
    owner = {}
    for position, region_id in enumerate(region_ids):
        union = set()
        for name in SPLIT_ORDER:
            per_region = split_data.get(name) or []
            ranges = per_region[position] if position < len(per_region) else []
            indices = expand_ranges(ranges)
            members[(region_id, name)] = indices
            union |= indices
        for index in union:
            if index in owner and owner[index] != region_id:
                warnings.append(f"index {index} appears in regions {owner[index]} and {region_id}")
            owner[index] = region_id
        summary = region_meta[region_id]
        expected = summary.get("n_points")
        if expected is not None and int(expected) != len(union):
            warnings.append(
                f"region {region_id}: n_points={expected} but ranges cover {len(union)} indices"
            )
    return members, region_ids, region_meta, warnings


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def _hover_text(points, index_region, index_split):
    return [
        f"index0={p['index'] - 1} index1={p['index']}<br>"
        f"{p['filename']}<br>"
        f"lat={p['lat']:.6f} lon={p['lon']:.6f}<br>"
        f"region={index_region.get(p['index'] - 1, '-')} "
        f"split={index_split.get(p['index'] - 1, '-')}"
        for p in points
    ]


def _map_trace_class():
    """Return the map-marker trace class, or ``None`` on unsupported plotly."""
    for name in ("Scattermap", "Scattermapbox"):
        trace_class = getattr(go, name, None)
        if trace_class is not None:
            return trace_class
    return None


def _mercator_y(lat):
    lat = max(-85.05112878, min(85.05112878, lat))
    return math.log(math.tan(math.pi / 4.0 + math.radians(lat) / 2.0))


def _mercator_lat(y):
    return math.degrees(2.0 * math.atan(math.exp(y)) - math.pi / 2.0)


def _map_view(points, width, height, padding=0.15):
    """Centre and zoom that fit ``points`` into a ``width`` x ``height`` map.

    Plotly does not auto-fit marker traces on map layouts, so compute the
    Mercator centre and the largest zoom that keeps every point in frame.
    """
    lons = [p["lon"] for p in points]
    lats = [p["lat"] for p in points]
    lon_span = max(max(lons) - min(lons), 1e-4)
    y_min, y_max = _mercator_y(min(lats)), _mercator_y(max(lats))
    y_span = max(y_max - y_min, 1e-6)
    center = {
        "lon": (min(lons) + max(lons)) / 2.0,
        "lat": _mercator_lat((y_min + y_max) / 2.0),
    }

    lon_span *= 1.0 + 2.0 * padding
    y_span *= 1.0 + 2.0 * padding
    # A zoom level tiles the whole world with 512 px tiles.
    zoom_lon = math.log2(360.0 * width / (lon_span * 512.0))
    zoom_lat = math.log2(2.0 * math.pi * height / (y_span * 512.0))
    zoom = max(0.0, min(20.0, min(zoom_lon, zoom_lat)))
    return {"center": center, "zoom": round(zoom, 2)}


def _scatter(points, name, color, index_region, index_split, symbol="circle", size=8,
             map_mode=False):
    lons = [p["lon"] for p in points]
    lats = [p["lat"] for p in points]
    common = dict(
        mode="markers",
        name=name,
        marker=dict(size=size, color=color, symbol=symbol),
        text=_hover_text(points, index_region, index_split),
        hoverinfo="text",
    )
    if map_mode:
        # MapLibre culls colliding symbol icons by default, which hides most
        # densely spaced points. Draw every marker instead.
        common["marker"]["allowoverlap"] = True
        return _map_trace_class()(lon=lons, lat=lats, **common)
    return go.Scatter(x=lons, y=lats, **common)


def build_figure(points, members, region_ids, region_meta, split_data, color_by="split",
                 map_style=DEFAULT_MAP_STYLE, width=1100, height=760):
    trace_class = _map_trace_class()
    map_mode = map_style != "none" and trace_class is not None
    symbols = MAP_SYMBOLS if map_mode else SPLIT_SYMBOLS
    by_index = {p["index"] - 1: p for p in points}
    index_region, index_split = {}, {}
    for (region_id, name), indices in members.items():
        for index in indices:
            index_region[index] = region_id
            index_split[index] = name

    selected = set(index_region)
    fig = go.Figure()

    unselected = [p for p in points if p["index"] - 1 not in selected]
    if unselected:
        fig.add_trace(
            _scatter(unselected, f"unselected ({len(unselected)})", "#cfcfcf",
                     index_region, index_split, size=6, map_mode=map_mode)
        )

    if color_by == "region":
        for region_id in region_ids:
            color = PALETTE[(region_id - 1) % len(PALETTE)]
            for name in SPLIT_ORDER:
                indices = sorted(i for i in members.get((region_id, name), set()) if i in by_index)
                if not indices:
                    continue
                members_points = [by_index[i] for i in indices]
                fig.add_trace(_scatter(
                    members_points, f"Region {region_id} · {name} ({len(indices)})",
                    color, index_region, index_split, symbol=symbols[name],
                    map_mode=map_mode,
                ))
    else:
        for name in SPLIT_ORDER:
            indices = sorted(
                i for region_id in region_ids
                for i in members.get((region_id, name), set())
                if i in by_index
            )
            if not indices:
                continue
            fig.add_trace(_scatter(
                [by_index[i] for i in indices], f"{name} ({len(indices)})",
                SPLIT_COLORS[name], index_region, index_split,
                symbol=symbols[name], map_mode=map_mode,
            ))

    route = split_data.get("route", "?")
    ratios = split_data.get("ratios", [])
    layout = dict(
        title=f"Split for route '{route}' (ratios={ratios}, regions={len(region_ids)})",
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        width=width,
        height=height,
    )
    if map_mode:
        layout_key = "map" if trace_class.__name__ == "Scattermap" else "mapbox"
        layout[layout_key] = dict(style=map_style, **_map_view(points, width, height))
        layout["margin"] = dict(l=20, r=20, t=80, b=20)
    else:
        layout.update(
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            yaxis=dict(scaleanchor="x", scaleratio=1),
            margin=dict(l=50, r=20, t=70, b=45),
        )
    fig.update_layout(**layout)
    return fig


def _write_png(fig, png_path, points, members, region_ids, region_meta, split_data,
               color_by, map_style):
    """Write a PNG snapshot, retrying without the basemap if tiles fail."""
    try:
        fig.write_image(png_path)
        return True
    except Exception as exc:  # noqa: BLE001 - kaleido/WebGL/network failures
        print(f"WARNING: PNG export with basemap failed: {exc}")
        if map_style == "none":
            print("Install the PNG renderer with: pip install -U kaleido")
            return False

    print("Retrying PNG export without the basemap ...")
    fallback = build_figure(
        points, members, region_ids, region_meta, split_data, color_by=color_by,
        map_style="none", width=PNG_WIDTH, height=PNG_HEIGHT,
    )
    try:
        fallback.write_image(png_path)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: PNG export failed: {exc}")
        print("Install the PNG renderer with: pip install -U kaleido")
        return False


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Plot a split.yml with plotly.")
    parser.add_argument(
        "--split", type=Path, default=None,
        help="Path to split.yml (default: <datadir>/<select_route>/split.yml for a single route).",
    )
    parser.add_argument(
        "--meta", type=Path, default=None,
        help="Directory of meta *.yml files (default: <split parent>/meta).",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Output HTML path (default: <split parent>/split_plot.html).",
    )
    parser.add_argument(
        "--map-style", choices=MAP_STYLES, default=DEFAULT_MAP_STYLE,
        help="Basemap for the plot (default: open-street-map). "
             "'none' draws plain latitude/longitude axes.",
    )
    parser.add_argument(
        "--color-by", choices=("split", "region"), default="split",
        help="Colour points by split (default) or by region.",
    )
    parser.add_argument(
        "--png", type=Path, default=None,
        help="Output PNG path (default: <out>.png, next to the HTML).",
    )
    parser.add_argument(
        "--no-png", action="store_true", help="Do not write the PNG snapshot.",
    )
    parser.add_argument("--open", action="store_true", help="Open the HTML in a browser.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.split is not None:
        split_path = Path(args.split)
        cfg = None
    else:
        try:
            cfg = _load_config()
        except Exception as exc:  # noqa: BLE001 - surface a friendly message
            print(f"Could not load config: {exc}")
            print("Pass --split <path/to/split.yml> explicitly.")
            return 1
        split_path = _default_split_path(cfg)

    if split_path is None or not split_path.is_file():
        print(f"split.yml not found: {split_path}")
        if cfg is None:
            try:
                cfg = _load_config()
            except Exception:  # noqa: BLE001
                cfg = None
        available = _available_splits(cfg) if cfg is not None else []
        if available:
            print("Available split files:")
            for path in available:
                print(f"  {path}")
        else:
            print("No split.yml files found in the configured datadir")
        return 1

    meta_dir = args.meta or split_path.parent / "meta"
    out_path = args.out or split_path.parent / "split_plot.html"

    points = load_meta_points(meta_dir)
    if not points:
        print(f"No valid lat/lon points found in {meta_dir}")
        return 1

    split_data = load_split(split_path)
    members, region_ids, region_meta, warnings = collect_split(split_data)

    for warning in warnings:
        print(f"WARNING: {warning}")

    known = {p["index"] - 1 for p in points}
    missing = sorted({i for indices in members.values() for i in indices} - known)
    if missing:
        preview = ", ".join(str(i) for i in missing[:10])
        more = "" if len(missing) <= 10 else f" (+{len(missing) - 10} more)"
        print(f"WARNING: {len(missing)} split indices have no meta point: {preview}{more}")

    if args.map_style != "none" and _map_trace_class() is None:
        print("WARNING: this plotly version has no map traces; using plain axes")

    fig = build_figure(
        points, members, region_ids, region_meta, split_data, args.color_by,
        map_style=args.map_style,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path)

    png_path = None if args.no_png else Path(args.png or out_path.with_suffix(".png"))
    png_saved = False
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        png_fig = build_figure(
            points, members, region_ids, region_meta, split_data, args.color_by,
            map_style=args.map_style, width=PNG_WIDTH, height=PNG_HEIGHT,
        )
        png_saved = _write_png(
            png_fig, png_path, points, members, region_ids, region_meta, split_data,
            args.color_by, args.map_style,
        )

    print(f"Loaded {len(points)} meta points from {meta_dir}")
    for name in SPLIT_ORDER:
        count = sum(len(members.get((region_id, name), set())) for region_id in region_ids)
        print(f"  {name}: {count} points")
    print(f"Regions: {len(region_ids)}")
    print(f"Saved plot to {out_path}")
    if png_saved:
        print(f"Saved PNG to {png_path}")

    if args.open:
        webbrowser.open(out_path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
