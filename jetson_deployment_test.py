from __future__ import annotations
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import os
import re
import sys
import ast
import json
import traceback
import argparse
from datetime import datetime, timedelta
from collections import OrderedDict
import time
import shutil
from pathlib import Path
from typing import Any, cast
import importlib.util

import pandas as pd
from tqdm import tqdm
import numpy as np
import cv2

PRED_META_COLUMNS = [
    'batch', 'frame', 'scope',
    'rp1_x_local', 'rp1_y_local', 'rp2_x_local', 'rp2_y_local',
    'rp1_lat', 'rp1_lon', 'rp2_lat', 'rp2_lon',
    'robot_bearing', 'robot_lat', 'robot_lon',
    'model_fps', 'fps', 'model_energy_j', 'model_fps_per_w',
    'pipeline_fps', 'pipeline_energy_j', 'pipeline_fps_per_w',
]

torch: Any = None
F: Any = None
DataLoader: Any = None
KarrDataset: Any = None
ai23: Any = None
ai33: Any = None
xr20: Any = None


def _select_logdir(log_root=None):
    log_root = Path(log_root) if log_root else (Path(__file__).resolve().parent / "log")
    runs = [d for d in log_root.iterdir() if d.is_dir()] if log_root.is_dir() else []
    if not runs:
        raise FileNotFoundError(f"No log runs found under {log_root}")
    runs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    print(f"Available log runs under {log_root}:")
    for i, d in enumerate(runs, 1):
        incomplete = []
        if not (d / "config.py").is_file():
            incomplete.append("missing config.py")
        if not (d / "best_model.pth").is_file():
            incomplete.append("missing best_model.pth")
        suffix = f"  <-- incomplete: {', '.join(incomplete)}" if incomplete else ""
        print(f"  [{i}] {d.name}{suffix}")
    while True:
        choice = input(f"Select log run [1-{len(runs)}]: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(runs):
            return runs[int(choice) - 1]
        print("Invalid selection, please try again.")


def _read_seed_from_logdir_name(logdir: Path) -> int | None:
    match = re.search(r"(?:^|_)seed(\d+)(?=_|$)", logdir.name)
    return int(match.group(1)) if match else None

def _read_gpu_id(config_path: Path, default: str | None = None) -> str | None:
    try:
        tree = ast.parse(config_path.read_text())
    except Exception:
        return default
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "gpu_id":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    return default

#Class untuk penyimpanan dan perhitungan update metric
class AverageMeter(object):
    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

SYSTEM_METRIC_KEYS = [
    'cpu_util_pct', 'gpu_util_pct',
    'power_w', 'power_avg_w',
    'ram_used_mb', 'vram_shared_mb', 'vram_torch_mb',
    'gpu_freq_mhz', 'gpu_temp_c', 'cpu_temp_c',
]

NUMERIC_LOG_KEYS = [
    'test_metric', 'test_wp_metric',
    'model_elapsed_time', 'model_fps', 'model_energy_j', 'model_fps_per_w',
    'pipeline_elapsed_time', 'pipeline_fps', 'pipeline_energy_j', 'pipeline_fps_per_w',
    'power_w', 'power_avg_w', 'cpu_util_pct', 'gpu_util_pct',
    'ram_used_mb', 'vram_shared_mb', 'vram_torch_mb',
    'gpu_freq_mhz', 'gpu_temp_c', 'cpu_temp_c',
]

def scoped_dataframe(log, scope: str):
    df = pd.DataFrame(log)
    if scope == "model":
        df = df.drop(columns=['pipeline_elapsed_time', 'pipeline_fps', 'pipeline_energy_j', 'pipeline_fps_per_w'], errors='ignore')
        rename = {key: f"model_{key}" for key in SYSTEM_METRIC_KEYS}
    else:
        df = df.drop(columns=['model_elapsed_time', 'model_fps', 'model_energy_j', 'model_fps_per_w'], errors='ignore')
        rename = {key: f"pipeline_{key}" for key in SYSTEM_METRIC_KEYS}
    return df.rename(columns=rename)

def _flatten_stats(obj: Any, prefix: str = "", out: OrderedDict | None = None) -> OrderedDict:
    """Recursively flatten nested jtop data into dot-joined scalar columns."""
    if out is None:
        out = OrderedDict()
    items = None
    if isinstance(obj, dict):
        items = obj.items()
    elif hasattr(obj, "items") and callable(getattr(obj, "items", None)):
        # GenericInterface objects (GPU, Memory, Fan) expose .items()
        items = obj.items()
    if items is not None:
        for key, value in items:
            _flatten_stats(value, f"{prefix}.{key}" if prefix else str(key), out)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            _flatten_stats(value, f"{prefix}.{i}" if prefix else str(i), out)
    elif prefix:
        if isinstance(obj, (datetime, timedelta)):
            out[prefix] = str(obj)
        elif isinstance(obj, (bool, int, float, str)) or obj is None:
            out[prefix] = obj
        elif isinstance(obj, (bytes, bytearray)):
            out[prefix] = obj.decode("utf-8", errors="replace")
        else:
            out[prefix] = str(obj)
    return out

def _jtop_full_state(jetson):
    """Read the complete underlying jtop service state."""
    try:
        parsed = json.loads(jetson.json())
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    # Fallback for older jetson-stats versions without a usable json() dump
    state = {}
    for key, attr in (
        ('uptime', 'uptime'),
        ('cpu', 'cpu'),
        ('gpu', 'gpu'),
        ('processes', 'processes'),
        ('mem', 'memory'),
        ('engines', 'engine'),
        ('temperature', 'temperature'),
        ('power', 'power'),
        ('fan', 'fan'),
    ):
        try:
            value = getattr(jetson, attr)
        except Exception:
            continue
        state[key] = value
    for key, attr in (('jc', 'jetson_clocks'), ('nvp', 'nvpmodel')):
        try:
            value = getattr(jetson, attr)
        except Exception:
            continue
        if value is not None:
            state[key] = value
    return state

def _collect_jetson_extras(jetson):
    extras: dict[str, Any] = {}
    try:
        nvp = jetson.nvpmodel
    except Exception:
        nvp = None
    if nvp is not None:
        for field in ('id', 'name', 'models', 'status'):
            try:
                extras[f"nvpmodel.{field}"] = getattr(nvp, field)
            except Exception:
                pass
    try:
        jc = jetson.jetson_clocks
    except Exception:
        jc = None
    if jc is not None:
        for field in ('status', 'boot'):
            try:
                extras[f"jetson_clocks.{field}"] = getattr(jc, field)
            except Exception:
                pass
        try:
            extras["jetson_clocks.is_config"] = jc.is_config()
        except Exception:
            pass
    for field in ('interval', 'interval_user'):
        try:
            extras[field] = getattr(jetson, field)
        except Exception:
            pass
    return extras

def read_jetson_board_meta(jetson):
    """Read static board/platform/libraries metadata once per run."""
    if jetson is None:
        return {}
    try:
        return _flatten_stats(jetson.board, prefix="board")
    except Exception as e:
        print(f"[jtop] failed to read board metadata: {e}")
        traceback.print_exc()
        return {}

_WARNED_ONCE: set[str] = set()

def _warn_once(key: str, message: str) -> None:
    """Print a diagnostic once without corrupting an active tqdm bar."""
    if key in _WARNED_ONCE:
        return
    _WARNED_ONCE.add(key)
    tqdm.write(message)

def _iter_jtop_engines(engines: Any):
    """Yield (name, engine_dict) from grouped or flat jtop engine data."""
    if not isinstance(engines, dict):
        return
    for name, value in engines.items():
        if not isinstance(value, dict):
            continue
        if 'online' in value or 'cur' in value:
            yield str(name), value
        else:
            yield from _iter_jtop_engines(value)

def _safe_simplified_stats(jetson) -> OrderedDict:
    """Build jtop's compact stats view without failing on missing fields."""
    stats: dict[str, Any] = {}
    try:
        stats['time'] = datetime.now()
    except Exception:
        pass
    try:
        stats['uptime'] = getattr(jetson, 'uptime')
    except Exception:
        pass
    try:
        cpu = jetson.cpu
        for idx, core in enumerate(cpu.get('cpu', [])):
            if not isinstance(core, dict):
                continue
            if core.get('online', True):
                if 'idle' in core:
                    stats[f"CPU{idx + 1}"] = 100 - int(core['idle'])
            else:
                stats[f"CPU{idx + 1}"] = 'OFF'
    except Exception:
        pass
    try:
        memory = jetson.memory
        ram = memory.get('RAM', {})
        if isinstance(ram, dict) and ram.get('tot', 0) > 0:
            stats['RAM'] = ram.get('used', 0) / ram['tot']
        swap = memory.get('SWAP', {})
        if isinstance(swap, dict) and swap.get('tot', 0) > 0:
            stats['SWAP'] = swap.get('used', 0) / swap['tot']
        emc = memory.get('EMC')
        if isinstance(emc, dict) and 'val' in emc:
            stats['EMC'] = emc['val']
        iram = memory.get('IRAM')
        if isinstance(iram, dict) and iram.get('tot', 0) > 0:
            stats['IRAM'] = float(iram.get('used', 0)) / iram['tot']
    except Exception:
        pass
    try:
        gpus = jetson.gpu
        gpu_values = gpus.values() if hasattr(gpus, 'values') else gpus
        for idx, gpu in enumerate(gpu_values):
            if not isinstance(gpu, dict):
                continue
            status = gpu.get('status')
            if isinstance(status, dict) and 'load' in status:
                gpu_name = 'GPU' if idx == 0 else f"GPU{idx}"
                stats[gpu_name] = status['load']
    except Exception:
        pass
    try:
        engines = jetson.engine
        for name, engine in _iter_jtop_engines(engines):
            if engine.get('online', False) and 'cur' in engine:
                stats[name] = engine['cur']
            else:
                stats[name] = 'OFF'
    except Exception:
        pass
    try:
        fans = jetson.fan
        if isinstance(fans, dict):
            for name, fan in fans.items():
                if not isinstance(fan, dict):
                    continue
                for idx, speed in enumerate(fan.get('speed', [])):
                    stats[f"Fan {name}{idx}"] = speed
    except Exception:
        pass
    try:
        temps = jetson.temperature
        if isinstance(temps, dict):
            for name, info in temps.items():
                if isinstance(info, dict) and 'temp' in info:
                    stats[f"Temp {name}"] = info['temp']
    except Exception:
        pass
    try:
        power = jetson.power
        if isinstance(power, dict) and power:
            rails = power.get('rail', {})
            if isinstance(rails, dict):
                for name, rail in rails.items():
                    if isinstance(rail, dict) and 'power' in rail:
                        stats[f"Power {name}"] = rail['power']
            tot = power.get('tot')
            if isinstance(tot, dict) and 'power' in tot:
                stats['Power TOT'] = tot['power']
    except Exception:
        pass
    try:
        jc = jetson.jetson_clocks
        if jc is not None:
            status = getattr(jc, 'status', None)
            if isinstance(status, bool):
                stats['jetson_clocks'] = 'ON' if status else 'OFF'
            else:
                stats['jetson_clocks'] = 'ON' if jc else 'OFF'
    except Exception:
        pass
    try:
        nvp = jetson.nvpmodel
        name = getattr(nvp, 'name', None) if nvp is not None else None
        if name is not None:
            stats['nvp model'] = name
    except Exception:
        pass
    return _flatten_stats(stats)

def read_jetson_raw(jetson):
    """Spin for one jtop update and return all available raw measurements.

    Returns None when jtop is unavailable or the read failed, otherwise a flat
    dict of every field jtop exposes for that update (full service state,
    simplified stats view, nvpmodel/jetson_clocks details and intervals).
    """
    if jetson is None:
        return None
    try:
        if not jetson.ok(spin=True):
            return None
        snapshot = _flatten_stats(_jtop_full_state(jetson))
        try:
            stats = jetson.stats
            if not isinstance(stats, dict):
                stats = _safe_simplified_stats(jetson)
            snapshot.update(_flatten_stats(stats, prefix="stats"))
        except Exception as e:
            stats = _safe_simplified_stats(jetson)
            if stats:
                snapshot.update({f"stats.{key}": value for key, value in stats.items()})
            else:
                _warn_once(f"simplified_stats:{e}",
                           f"[jtop] failed to read simplified stats: {e}")
        try:
            snapshot.update(_flatten_stats(_collect_jetson_extras(jetson)))
        except Exception as e:
            _warn_once(f"extras:{e}", f"[jtop] failed to read jtop extras: {e}")
        return snapshot
    except Exception as e:
        _warn_once(f"raw_stats:{e}", f"[jtop] failed to read raw stats: {e}")
        return None

def jetson_stat(jetson, config: Any, raw_snapshot: dict | None = None):
    stat = {
        'power_w': float('nan'),
        'power_avg_w': float('nan'),
        'cpu_util_pct': float('nan'),
        'gpu_util_pct': float('nan'),
        'ram_used_mb': float('nan'),
        'vram_shared_mb': float('nan'),
        'vram_torch_mb': float('nan'),
        'gpu_freq_mhz': float('nan'),
        'gpu_temp_c': float('nan'),
        'cpu_temp_c': float('nan'),
    }
    if jetson is not None and raw_snapshot is not None:
        try:
            power = jetson.power['tot']
            stat['power_w'] = power['power'] / 1000.0
            stat['power_avg_w'] = power['avg'] / 1000.0 if 'avg' in power else stat['power_w']

            cpu = jetson.cpu['total']
            stat['cpu_util_pct'] = min(100.0, max(0.0, cpu['user'] + cpu['nice'] + cpu['system']))

            for name in jetson.gpu:
                gpu_info = jetson.gpu[name]
                if 'status' in gpu_info and 'load' in gpu_info['status']:
                    stat['gpu_util_pct'] = float(gpu_info['status']['load'])
                if 'freq' in gpu_info and 'cur' in gpu_info['freq']:
                    freq = gpu_info['freq']['cur']
                    stat['gpu_freq_mhz'] = freq / 1000.0 if freq > 10000 else float(freq)
                break

            ram = jetson.memory['RAM']
            stat['ram_used_mb'] = ram['used'] / 1024.0
            stat['vram_shared_mb'] = ram['shared'] / 1024.0 if 'shared' in ram else 0.0

            temps = jetson.temperature
            if 'gpu' in temps and temps['gpu'].get('online', False):
                stat['gpu_temp_c'] = float(temps['gpu']['temp'])
            if 'cpu' in temps and temps['cpu'].get('online', False):
                stat['cpu_temp_c'] = float(temps['cpu']['temp'])
        except Exception as e:
            _warn_once(f"stat:{e}", f"[jtop] failed to read stats: {e}")

    try:
        stat['vram_torch_mb'] = torch.cuda.memory_allocated(config.gpu_device) / (1024.0 ** 2)
    except Exception:
        pass
    return stat

def _progress_postfix_width() -> int:
    """Columns available for postfix without wrapping the tqdm line."""
    try:
        cols = shutil.get_terminal_size(fallback=(80, 24)).columns
    except Exception:
        cols = 80
    # Fixed chrome: percentage (4), bar (12), counters (~15), separators (~3).
    return max(8, cols - 34)

def _fit_postfix(fields: list[tuple[str, str]], max_width: int) -> str:
    """Join metric fields compactly, dropping/truncating so it never wraps."""
    out = ""
    for key, value in fields:
        part = f"{key}={value}"
        candidate = f"{out} {part}".strip()
        if len(candidate) > max_width:
            if not out:
                return candidate[:max_width]
            break
        out = candidate
    return out

def measure_baseline_power(jetson, samples=5, interval=0.2):
    """Measure idle baseline power and also return the raw jtop snapshots."""
    if jetson is None:
        return float('nan'), []
    readings = []
    raw_snapshots = []
    for _ in range(samples):
        raw_snapshot = read_jetson_raw(jetson)
        if raw_snapshot is not None:
            raw_snapshots.append({'timestamp': time.time(), **raw_snapshot})
            try:
                power = jetson.power['tot']
                readings.append((power['avg'] if 'avg' in power else power['power']) / 1000.0)
            except Exception as e:
                _warn_once(f"baseline:{e}", f"[jtop] failed to read baseline power: {e}")
        time.sleep(interval)
    return (float(np.mean(readings)) if readings else float('nan')), raw_snapshots

def _is_constant_series(series) -> bool:
    non_null = series.dropna()
    if non_null.empty:
        return False
    first = non_null.iloc[0]
    try:
        return all(value == first for value in non_null.iloc[1:])
    except Exception:
        return False

def _write_raw_stats_csv(path: Path, raw_rows: list[dict[str, Any]]) -> None:
    """Write raw stats as a key,value metadata section plus measurements table."""
    meta_columns = ['batch', 'warmup', 'timestamp']
    all_columns = list(dict.fromkeys(key for row in raw_rows for key in row.keys()))
    raw_df = pd.DataFrame(raw_rows).reindex(columns=all_columns)

    constant_keys = []
    varying_keys = []
    for key in sorted(k for k in all_columns if k not in meta_columns):
        series = raw_df[key]
        if series.dropna().empty:
            continue
        if _is_constant_series(series):
            constant_keys.append(key)
        else:
            varying_keys.append(key)

    metadata_rows = []
    for key in constant_keys:
        metadata_rows.append({'key': key, 'value': raw_df[key].dropna().iloc[0]})

    measurement_df = raw_df.reindex(columns=meta_columns + varying_keys)
    with open(path, 'w', newline='') as f:
        f.write('key,value\n')
        if metadata_rows:
            pd.DataFrame(metadata_rows, columns=['key', 'value']).to_csv(
                f, index=False, header=False, lineterminator='\n'
            )
        f.write('\n')
        measurement_df.to_csv(f, index=False, lineterminator='\n')

def test(data_loader, model, config: Any, jetson=None, warmup_batches=3, scope="pipeline", output_dir: Path | None = None):
    score = {
        'total_metric': AverageMeter(),
        'wp_metric': AverageMeter()
    }

    log: dict[str, list[Any]] = OrderedDict([
        ('batch', []),
        ('warmup', []),
        ('test_metric', []),
        ('test_wp_metric', []),
        ('model_elapsed_time', []),
        ('model_fps', []),
        ('model_energy_j', []),
        ('model_fps_per_w', []),
        ('pipeline_elapsed_time', []),
        ('pipeline_fps', []),
        ('pipeline_energy_j', []),
        ('pipeline_fps_per_w', []),
        ('power_w', []),
        ('power_avg_w', []),
        ('cpu_util_pct', []),
        ('gpu_util_pct', []),
        ('ram_used_mb', []),
        ('vram_shared_mb', []),
        ('vram_torch_mb', []),
        ('gpu_freq_mhz', []),
        ('gpu_temp_c', []),
        ('cpu_temp_c', []),
    ])
    batch_ke = 1

    save_dir = output_dir if output_dir is not None else config.logdir / "offline_test"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_dir_log = save_dir
    save_path = save_dir_log / f'test_log_{config.select_route}_{scope}.csv'
    pred_meta_path = save_dir / f'pred_meta_{"_".join(config.select_route)}_{scope}.csv'
    raw_stat_path = save_dir / f'jetson_raw_{"_".join(config.select_route)}_{scope}.csv'
    meta_rows = []
    raw_rows: list[dict[str, Any]] = []

    model.eval()
    board_meta = read_jetson_board_meta(jetson)
    baseline_power_w, baseline_snapshots = measure_baseline_power(jetson)
    for snapshot in baseline_snapshots:
        raw_row = {'batch': 'baseline', 'warmup': float('nan')}
        raw_row.update(board_meta)
        raw_row.update(snapshot)
        raw_rows.append(raw_row)
    if np.isfinite(baseline_power_w):
        print(f"[jtop] baseline power: {baseline_power_w:.2f} W")

    prog_bar = tqdm(
        total=len(data_loader),
        leave=True,
        dynamic_ncols=False,
        mininterval=0.2,
        bar_format='{percentage:3.0f}%|{bar:10}| {n_fmt}/{total_fmt} {postfix}',
    )

    try:
        with torch.no_grad():
            data_iter = iter(data_loader)

            for _ in range(len(data_loader)):
                data = next(data_iter)
                fetch_end_time = time.perf_counter()
                lidar_elapsed_time = data['lidar_elapsed_time'].item()

                bev_segs = []
                bev_deps = []
                front_segs = []
                front_deps = []
                for i in range(0, config.seq_len):
                    bev_segs.append(data['bev_segs'][i].to(config.gpu_device, dtype=config.dtype))
                    bev_deps.append(data['bev_deps'][i].to(config.gpu_device, dtype=config.dtype))
                    front_segs.append(data['front_segs'][i].to(config.gpu_device, dtype=config.dtype))
                    front_deps.append(data['front_deps'][i].to(config.gpu_device, dtype=config.dtype))

                rp1 = torch.stack(data['rp1'], dim=1).to(config.gpu_device, dtype=config.dtype)
                rp2 = torch.stack(data['rp2'], dim=1).to(config.gpu_device, dtype=config.dtype)
                gt_velocity = data['velocity'].to(config.gpu_device, dtype=config.dtype)
                if gt_velocity.dim() == 1:
                    gt_velocity = gt_velocity.unsqueeze(1)
                gt_waypoints = [torch.stack(data['waypoints'][j], dim=1).to(config.gpu_device, dtype=config.dtype) for j in range(0, config.pred_len)]
                gt_waypoints = torch.stack(gt_waypoints, dim=1).to(config.gpu_device, dtype=config.dtype)

                #forward pass
                torch.cuda.synchronize(config.gpu_device)
                model_start_time = time.perf_counter()
                pred_wp = model(bev_segs, bev_deps, front_segs, front_deps, rp1, rp2, gt_velocity)
                torch.cuda.synchronize(config.gpu_device)
                model_elapsed_time = time.perf_counter() - model_start_time
                pipeline_elapsed_time = lidar_elapsed_time + (time.perf_counter() - fetch_end_time)

                #baca statistik jetson (daya, cpu, gpu, ram, vram) + snapshot mentah jtop
                raw_snapshot = read_jetson_raw(jetson)
                stat = jetson_stat(jetson, config, raw_snapshot=raw_snapshot)
                if raw_snapshot is not None:
                    raw_row = {
                        'batch': batch_ke,
                        'warmup': batch_ke <= warmup_batches,
                    }
                    raw_row.update(board_meta)
                    raw_row.update(raw_snapshot)
                    raw_row['timestamp'] = time.time()
                    raw_rows.append(raw_row)

                #hitung metrik deploy turunan (energi neto memakai baseline daya idle)
                is_warmup = batch_ke <= warmup_batches
                model_fps = 1.0 / model_elapsed_time if model_elapsed_time > 0 else float('nan')
                pipeline_fps = 1.0 / pipeline_elapsed_time if pipeline_elapsed_time > 0 else float('nan')
                net_power_w = stat['power_avg_w'] - baseline_power_w
                if np.isfinite(net_power_w):
                    model_energy_j = net_power_w * model_elapsed_time
                    pipeline_energy_j = net_power_w * pipeline_elapsed_time
                else:
                    model_energy_j = float('nan')
                    pipeline_energy_j = float('nan')
                model_fps_per_w = model_fps / net_power_w if np.isfinite(net_power_w) and net_power_w > 0 else float('nan')
                pipeline_fps_per_w = pipeline_fps / net_power_w if np.isfinite(net_power_w) and net_power_w > 0 else float('nan')

                #compute metric
                metric_wp = F.l1_loss(pred_wp.to(gt_waypoints.dtype), gt_waypoints)
                total_metric = metric_wp.item()

                score['total_metric'].update(total_metric)
                score['wp_metric'].update(metric_wp.item())

                #update visualisasi progress bar (ringkas + dibatasi lebar terminal)
                def _fmt(value, spec=".2f"):
                    try:
                        return format(float(value), spec)
                    except Exception:
                        return "nan"

                postfix_fields = [
                    ('te', _fmt(score['total_metric'].avg, ".3f")),
                    ('wp', _fmt(score['wp_metric'].avg, ".3f")),
                    ('mfps', _fmt(model_fps, ".1f")),
                    ('pfps', _fmt(pipeline_fps, ".1f")),
                    ('pwr', _fmt(stat['power_avg_w'], ".1f")),
                    ('cpu', _fmt(stat['cpu_util_pct'], ".0f")),
                    ('gpu', _fmt(stat['gpu_util_pct'], ".0f")),
                    ('mj', _fmt(model_energy_j, ".1f")),
                    ('pj', _fmt(pipeline_energy_j, ".1f")),
                    ('mfpsw', _fmt(model_fps_per_w, ".1f")),
                    ('pfpsw', _fmt(pipeline_fps_per_w, ".1f")),
                ]
                postfix = _fit_postfix(postfix_fields, _progress_postfix_width())

                #simpan history test ke file csv, ambil dari hasil kalkulasi metric langsung, jangan dari averagemeter
                log['batch'].append(batch_ke)
                log['warmup'].append(is_warmup)
                log['test_metric'].append(total_metric)
                log['test_wp_metric'].append(metric_wp.item())
                log['model_elapsed_time'].append(model_elapsed_time)
                log['model_fps'].append(model_fps)
                log['model_energy_j'].append(model_energy_j)
                log['model_fps_per_w'].append(model_fps_per_w)
                log['pipeline_elapsed_time'].append(pipeline_elapsed_time)
                log['pipeline_fps'].append(pipeline_fps)
                log['pipeline_energy_j'].append(pipeline_energy_j)
                log['pipeline_fps_per_w'].append(pipeline_fps_per_w)
                log['power_w'].append(stat['power_w'])
                log['power_avg_w'].append(stat['power_avg_w'])
                log['cpu_util_pct'].append(stat['cpu_util_pct'])
                log['gpu_util_pct'].append(stat['gpu_util_pct'])
                log['ram_used_mb'].append(stat['ram_used_mb'])
                log['vram_shared_mb'].append(stat['vram_shared_mb'])
                log['vram_torch_mb'].append(stat['vram_torch_mb'])
                log['gpu_freq_mhz'].append(stat['gpu_freq_mhz'])
                log['gpu_temp_c'].append(stat['gpu_temp_c'])
                log['cpu_temp_c'].append(stat['cpu_temp_c'])

                #isikan metadata prediksi (satu baris per frame)
                frame_name = data['filename'][0] if isinstance(data['filename'], (list, tuple)) else data['filename']
                meta_row = {
                    'batch': batch_ke,
                    'frame': frame_name,
                    'scope': scope,
                    'rp1_x_local': float(rp1[0][0].item()),
                    'rp1_y_local': float(rp1[0][1].item()),
                    'rp2_x_local': float(rp2[0][0].item()),
                    'rp2_y_local': float(rp2[0][1].item()),
                    'rp1_lat': float(data['rp1_lat'].item()),
                    'rp1_lon': float(data['rp1_lon'].item()),
                    'rp2_lat': float(data['rp2_lat'].item()),
                    'rp2_lon': float(data['rp2_lon'].item()),
                    'robot_bearing': float(data['bearing_robot'].item()),
                    'robot_lat': float(data['lat_robot'].item()),
                    'robot_lon': float(data['lon_robot'].item()),
                    'model_fps': float(model_fps),
                    'fps': float(pipeline_fps),
                    'model_energy_j': float('nan'),
                    'model_fps_per_w': float('nan'),
                    'pipeline_fps': float('nan'),
                    'pipeline_energy_j': float('nan'),
                    'pipeline_fps_per_w': float('nan'),
                }
                if scope == "model":
                    meta_row['model_energy_j'] = float(model_energy_j)
                    meta_row['model_fps_per_w'] = float(model_fps_per_w)
                else:
                    meta_row['pipeline_fps'] = float(pipeline_fps)
                    meta_row['pipeline_energy_j'] = float(pipeline_energy_j)
                    meta_row['pipeline_fps_per_w'] = float(pipeline_fps_per_w)
                meta_rows.append(meta_row)

                batch_ke += 1
                prog_bar.set_postfix_str(postfix, refresh=False) # type: ignore
                prog_bar.update(1)

        #batas sampel setelah warm-up
        warm = min(warmup_batches, max(len(log['batch']) - 1, 0))
        clean = {key: np.asarray(log[key][warm:], dtype=float) for key in NUMERIC_LOG_KEYS}

        def _mean(key):
            values = clean[key]
            return float(np.nanmean(values)) if values.size else float('nan')

        def _std(key):
            values = clean[key]
            return float(np.nanstd(values)) if values.size else float('nan')

        def _pct(key, q):
            values = clean[key]
            return float(np.nanpercentile(values, q)) if values.size else float('nan')

        def _max(key):
            values = clean[key]
            return float(np.nanmax(values)) if values.size else float('nan')

        def _safe_fps(elapsed):
            return 1.0 / elapsed if np.isfinite(elapsed) and elapsed > 0 else float('nan')

        def _append_summary(label, values):
            log['batch'].append(label)
            log['warmup'].append(float('nan'))
            for key in NUMERIC_LOG_KEYS:
                log[key].append(values.get(key, float('nan')))

        avg_model_elapsed = _mean('model_elapsed_time')
        avg_pipeline_elapsed = _mean('pipeline_elapsed_time')
        _append_summary("avg", {
            'test_metric': _mean('test_metric'),
            'test_wp_metric': _mean('test_wp_metric'),
            'model_elapsed_time': avg_model_elapsed,
            'model_fps': _safe_fps(avg_model_elapsed),
            'model_energy_j': _mean('model_energy_j'),
            'model_fps_per_w': _mean('model_fps_per_w'),
            'pipeline_elapsed_time': avg_pipeline_elapsed,
            'pipeline_fps': _safe_fps(avg_pipeline_elapsed),
            'pipeline_energy_j': _mean('pipeline_energy_j'),
            'pipeline_fps_per_w': _mean('pipeline_fps_per_w'),
            'power_w': _mean('power_w'),
            'power_avg_w': _mean('power_avg_w'),
            'cpu_util_pct': _mean('cpu_util_pct'),
            'gpu_util_pct': _mean('gpu_util_pct'),
            'ram_used_mb': _mean('ram_used_mb'),
            'vram_shared_mb': _mean('vram_shared_mb'),
            'vram_torch_mb': _mean('vram_torch_mb'),
            'gpu_freq_mhz': _mean('gpu_freq_mhz'),
            'gpu_temp_c': _mean('gpu_temp_c'),
            'cpu_temp_c': _mean('cpu_temp_c'),
        })

        _append_summary("stddev", {
            'test_metric': _std('test_metric'),
            'test_wp_metric': _std('test_wp_metric'),
            'model_elapsed_time': _std('model_elapsed_time'),
            'model_fps': _std('model_fps'),
            'model_energy_j': _std('model_energy_j'),
            'model_fps_per_w': _std('model_fps_per_w'),
            'pipeline_elapsed_time': _std('pipeline_elapsed_time'),
            'pipeline_fps': _std('pipeline_fps'),
            'pipeline_energy_j': _std('pipeline_energy_j'),
            'pipeline_fps_per_w': _std('pipeline_fps_per_w'),
            'power_w': _std('power_w'),
            'power_avg_w': _std('power_avg_w'),
            'cpu_util_pct': _std('cpu_util_pct'),
            'gpu_util_pct': _std('gpu_util_pct'),
            'ram_used_mb': _std('ram_used_mb'),
            'vram_shared_mb': _std('vram_shared_mb'),
            'vram_torch_mb': _std('vram_torch_mb'),
            'gpu_freq_mhz': _std('gpu_freq_mhz'),
            'gpu_temp_c': _std('gpu_temp_c'),
            'cpu_temp_c': _std('cpu_temp_c'),
        })

        for label, q in (("p50", 50), ("p95", 95), ("p99", 99)):
            model_pct = _pct('model_elapsed_time', q)
            pipeline_pct = _pct('pipeline_elapsed_time', q)
            _append_summary(label, {
                'model_elapsed_time': model_pct,
                'model_fps': _safe_fps(model_pct),
                'model_energy_j': _pct('model_energy_j', q),
                'model_fps_per_w': _pct('model_fps_per_w', q),
                'pipeline_elapsed_time': pipeline_pct,
                'pipeline_fps': _safe_fps(pipeline_pct),
                'pipeline_energy_j': _pct('pipeline_energy_j', q),
                'pipeline_fps_per_w': _pct('pipeline_fps_per_w', q),
            })

        _append_summary("max", {
            'ram_used_mb': _max('ram_used_mb'),
            'vram_shared_mb': _max('vram_shared_mb'),
            'vram_torch_mb': _max('vram_torch_mb'),
        })
    finally:
        prog_bar.close()
        try:
            scoped_dataframe(log, scope).to_csv(save_path, index=False)
        except Exception as e:
            print(f"failed to save csv log: {e}")
            traceback.print_exc()
        try:
            pd.DataFrame(meta_rows, columns=PRED_META_COLUMNS).to_csv(pred_meta_path, index=False)
        except Exception as e:
            print(f"failed to save prediction metadata: {e}")
            traceback.print_exc()
        try:
            _write_raw_stats_csv(raw_stat_path, raw_rows)
        except Exception as e:
            print(f"failed to save raw jetson stats: {e}")
            traceback.print_exc()

    return log

def main():
    global torch, F, DataLoader, KarrDataset, ai23, ai33, xr20

    parser = argparse.ArgumentParser(description="Model benchmarking in Jetson board")
    parser.add_argument("--route", action='append', type=str, help='set routes, you can combine multiple routes. e.g: --route "a" --route "b" ...')
    parser.add_argument("--warmup", type=int, default=3, help='number of warm-up batches excluded from summary stats (default: 3)')
    parser.add_argument("--mode", choices=["model", "pipeline", "both"], default="both", help='benchmark scope: model only, pipeline (PolarSeg+projection+model), or both (default: both)')
    parser.add_argument("--logdir", type=Path, default=None, help='path to a specific log run directory containing config.py and best_model.pth; when omitted, the interactive selector is used')
    args = parser.parse_args()

    if args.logdir is not None:
        logdir = args.logdir.expanduser().resolve()
        if not logdir.is_dir():
            parser.error(f"--logdir is not a directory: {logdir}")
        missing = [name for name in ("config.py", "best_model.pth") if not (logdir / name).is_file()]
        if missing:
            parser.error(f"--logdir {logdir} is incomplete, missing: {', '.join(missing)}")
    else:
        logdir = _select_logdir()
    gpu_id = _read_gpu_id(logdir / "config.py") or os.environ.get("CUDA_VISIBLE_DEVICES") or "0"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    try:
        from jtop import jtop  # type: ignore
    except ImportError as e:
        print(f"[jtop] import failed, system metrics will be NaN: {e}")
        jtop = None

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from xr20_model import xr20
    from ai23_model import ai23
    from ai33_model import ai33
    from jetson_deployment_dataloader import KarrDataset
    from config import set_seed

    torch.backends.cudnn.benchmark = True

    # Load config from the selected log run
    config_path = logdir / "config.py"
    spec = importlib.util.spec_from_file_location("config", config_path)
    assert spec is not None and spec.loader is not None, f"Failed to load spec/loader from {config_path}"
    log_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(log_config)
    config = cast(Any, log_config.GlobalConfig())
    config.logdir = logdir
    config.datadir = Path("/mnt/nvme/preload_test_split")

    seed_value = _read_seed_from_logdir_name(logdir)
    if seed_value is None:
        seed_value = getattr(config, "seed", 42)
    set_seed(seed_value)
    print(f"Set seed: {seed_value}")

    available_route = ["ugm_baru", "ringroad-711", "utara", "selatan"]
    if len(sys.argv) == 1:
        print("\nAvailable route: ")
        for i, route in enumerate(available_route, 1):
            print(f"  [{i}] {route}")
        choices = input("Select routes [e.g. 1 3]: ").split()
        config.select_route = [
            available_route[int(c) - 1]
            for c in dict.fromkeys(choices)
            if c.isdigit() and 0 < int(c) <= len(available_route)
        ]
    elif args.route:
        config.select_route = args.route
    print("Selected route: ", config.select_route)

    #IMPORT MODEL dan load bobot
    model_name = config.logdir.name.split('_', 1)[0] # ambil nama model dari nama folder log
    print("IMPORT ARSITEKTUR DL DAN COMPILE")
    print("current model of Logdir: ", model_name)
    model = None
    if model_name == "ai23":
        model = ai23(config, device=config.gpu_device).to(config.gpu_device, dtype=config.dtype)
    elif model_name == "ai33":
        model = ai33(config, device=config.gpu_device).to(config.gpu_device, dtype=config.dtype)
    elif model_name == "xr20":
        model = xr20(config, device=config.gpu_device).to(config.gpu_device, dtype=config.dtype)
    assert model is not None, f"Unknown model architecture: {model_name}"
    model.load_state_dict(torch.load(config.logdir / 'best_model.pth'))

    modes = ["model", "pipeline"] if args.mode == "both" else [args.mode]

    for mode in modes:
        test_lidar_from_scratch = (mode == "pipeline")

        karr_dataset = KarrDataset(config=config, phase="test", test_lidar_from_scratch=test_lidar_from_scratch)

        dataloader_test = DataLoader(karr_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

        #mulai jtop untuk log daya, cpu, gpu, ram, dan vram
        jetson = None
        if jtop is not None:
            try:
                jetson = jtop()
                jetson.start()
            except Exception as e:
                print(f"[jtop] unavailable, energy stats will be NaN: {e}")
                if "Mismatch version" in str(e):
                    print("[jtop] pin the conda client to the running service version, e.g. "
                          "pip install 'jetson-stats==7.2.2'; if the system package was upgraded, "
                          "also run: sudo systemctl restart jtop.service")
                jetson = None

        #tampilkan info board dan mode daya
        if jetson is not None:
            try:
                if jetson.ok(spin=True):
                    board = jetson.board.get('hardware', {})
                    print(f"[jtop] board={board.get('Model', 'unknown')} "
                          f"nvpmodel={jetson.nvpmodel} jetson_clocks={jetson.jetson_clocks} "
                          f"interval={jetson.interval}s")
            except Exception as e:
                print(f"[jtop] failed to read board metadata: {e}")

        #test
        try:
            test_log = test(dataloader_test, model, config, jetson, args.warmup, scope=mode)
        finally:
            if jetson is not None:
                jetson.close()

        #kosongkan cuda chace
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
