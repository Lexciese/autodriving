import argparse
import importlib
import importlib.util
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from torch import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm

torch.backends.cudnn.benchmark = True

from a_dataloader import KarrDataset, SplitDataset

# use the config from the log directory
from config import GlobalConfig, select_logdir, set_seed

DEFAULT_SEED = 42
SEED_IN_LOGDIR_RE = re.compile(r"_seed(\d+)(?:_|$)")

# model name -> (module name, class name); imported lazily so only the
# selected architecture needs to be available.
MODEL_REGISTRY = {
    "ai23": ("ai23_model", "ai23"),
    "ai33": ("ai33_model", "ai33"),
    "xr20": ("xr20_model", "xr20"),
}


def resolve_seed(logdir: Path, cli_seed: int | None) -> tuple[int, str]:
    """Resolve the seed from --seed, then the log filename, then the default."""
    if cli_seed is not None:
        return int(cli_seed), "--seed"
    match = SEED_IN_LOGDIR_RE.search(Path(logdir).name)
    if match:
        return int(match.group(1)), "log filename"
    return DEFAULT_SEED, "default"


def load_model_class(model_name: str):
    module_name, class_name = MODEL_REGISTRY[model_name]
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def resolve_model_from_logdir(logdir: Path) -> str | None:
    """Infer the model architecture from the log folder prefix, if known."""
    prefix = Path(logdir).name.split("_", 1)[0]
    return prefix if prefix in MODEL_REGISTRY else None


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

def test(data_loader, model, config: GlobalConfig):
    wp_columns = [f'l1_loss_wp{i + 1}' for i in range(config.pred_len)]

    log = OrderedDict([
        ('batch', []),
        ('test_metric', []),
    ])
    for column in wp_columns:
        log[column] = []
    log['model_elapsed_time'] = []

    score = {'test_metric': AverageMeter()}
    for column in wp_columns:
        score[column] = AverageMeter()

    batch_ke = 1

    save_dir = config.logdir / "offline_test"
    save_dir.mkdir(parents=True, exist_ok=True)
    if len(config.select_route) != 1:
        raise ValueError("test_l1loss_wp.py requires exactly one select_route per run")
    route = config.select_route[0]
    test_log_path = save_dir / f'test_log_per_wp_{route}.csv'

    model.eval()

    with torch.no_grad():
        prog_bar = tqdm(total=len(data_loader))

        for data in data_loader:
            bev_segs = []
            bev_deps = []
            front_segs = []
            front_deps = []
            for i in range(0, config.seq_len):
                bev_segs.append(torch.tensor(data['bev_segs'][i]).to(config.gpu_device, dtype=config.dtype))
                bev_deps.append(torch.tensor(data['bev_deps'][i]).to(config.gpu_device, dtype=config.dtype))
                front_segs.append(torch.tensor(data['front_segs'][i]).to(config.gpu_device, dtype=config.dtype))
                front_deps.append(torch.tensor(data['front_deps'][i]).to(config.gpu_device, dtype=config.dtype))

            rp1 = torch.stack(data['rp1'], dim=1).to(config.gpu_device, dtype=config.dtype)
            rp2 = torch.stack(data['rp2'], dim=1).to(config.gpu_device, dtype=config.dtype)
            gt_velocity = data['velocity'].to(config.gpu_device, dtype=config.dtype)
            if gt_velocity.dim() == 1:
                gt_velocity = gt_velocity.unsqueeze(1)
            gt_waypoints = [torch.stack(data['waypoints'][j], dim=1).to(config.gpu_device, dtype=config.dtype) for j in range(0, config.pred_len)]
            gt_waypoints = torch.stack(gt_waypoints, dim=1).to(config.gpu_device, dtype=config.dtype)

            #forward pass
            model_start_time = time.time()
            pred_wp = model(bev_segs, bev_deps, front_segs, front_deps, rp1, rp2, gt_velocity)
            model_elapsed_time = time.time() - model_start_time

            #compute metric: overall L1 and per-waypoint L1
            metric_wp = F.l1_loss(pred_wp, gt_waypoints)
            total_metric = metric_wp.item()

            # pred_wp/gt_waypoints shape: (batch, pred_len, xy)
            # mean over batch and xy leaves one L1 value per waypoint
            per_wp_l1 = F.l1_loss(pred_wp, gt_waypoints, reduction='none').mean(dim=(0, 2))
            per_wp_values = [float(per_wp_l1[i].item()) for i in range(config.pred_len)]
            if len(per_wp_values) != len(wp_columns):
                raise ValueError(
                    f"model returned {len(per_wp_values)} waypoints but config.pred_len is {config.pred_len}"
                )

            score['test_metric'].update(total_metric)
            for column, value in zip(wp_columns, per_wp_values):
                score[column].update(value)

            #update visualisasi progress bar
            postfix = OrderedDict([('te_total_m', score['test_metric'].avg)])
            for column in wp_columns:
                postfix[column] = score[column].avg

            #simpan history test ke file csv, ambil dari hasil kalkulasi metric langsung, jangan dari averagemeter
            log['batch'].append(batch_ke)
            log['test_metric'].append(total_metric)
            for column, value in zip(wp_columns, per_wp_values):
                log[column].append(value)
            log['model_elapsed_time'].append(model_elapsed_time)
            pd.DataFrame(log).to_csv(test_log_path, index=False)

            batch_ke += 1
            prog_bar.set_postfix(postfix)
            prog_bar.update(1)
        prog_bar.close()

        #nilai mentah sebelum baris summary ditambahkan
        raw = {key: list(values) for key, values in log.items() if key != 'batch'}

        #ketika semua sudah selesai, hitung rata2 performa pada log
        log['batch'].append("avg")
        for key, values in raw.items():
            log[key].append(np.mean(values))

        #ketika semua sudah selesai, hitung VARIANCE performa pada log
        log['batch'].append("stddev")
        for key, values in raw.items():
            log[key].append(np.std(values))

        #paste ke csv file
        pd.DataFrame(log).to_csv(test_log_path, index=False)

    return log


def main():
    parser = argparse.ArgumentParser(description="Offline test logging per-waypoint L1 loss.")
    parser.add_argument("--logdir", type=Path, default=None,
                        help="log run directory containing config.py and best_model.pth; "
                             "when omitted, the interactive selector is used")
    parser.add_argument("--route", action="append", metavar="ROUTE",
                        help='route to test; repeat for multiple routes, e.g. --route "a" --route "b". '
                             'Defaults to GlobalConfig.select_route')
    parser.add_argument("--seed", type=int, default=None,
                        help="seed value; defaults to the seed in the log filename, then 42")
    args = parser.parse_args()

    # Defaults to the base GlobalConfig route list (not the log run's routes).
    default_routes = list(GlobalConfig.select_route)
    routes = args.route if args.route else default_routes
    routes = list(dict.fromkeys(routes))
    if not routes:
        parser.error("no routes selected")

    # Load default config
    config: GlobalConfig = GlobalConfig()

    # Load config from the selected log run
    if args.logdir is not None:
        logdir = args.logdir.expanduser().resolve()
        if not logdir.is_dir():
            parser.error(f"--logdir is not a directory: {logdir}")
        missing = [name for name in ("config.py", "best_model.pth") if not (logdir / name).is_file()]
        if missing:
            parser.error(f"--logdir {logdir} is incomplete, missing: {', '.join(missing)}")
    else:
        logdir = select_logdir()
    config_path = logdir / "config.py"
    spec = importlib.util.spec_from_file_location("config", config_path)
    log_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(log_config)
    config = cast(GlobalConfig, log_config.GlobalConfig())
    config.logdir = logdir

    model_name = resolve_model_from_logdir(logdir)
    if model_name is None:
        parser.error(
            f"cannot detect model from log folder '{logdir.name}'; "
            f"expected a name starting with one of: {', '.join(MODEL_REGISTRY)}"
        )
    config.model = model_name

    seed_value, seed_source = resolve_seed(logdir, args.seed)
    config.seed = seed_value
    set_seed(seed_value)
    print(f"Set seed: {seed_value} (from {seed_source})")
    print(f"Selected model: {model_name} (from log filename)")
    print(f"Selected route(s): {routes}")

    #SET GPU YANG AKTIF
    torch.backends.cudnn.benchmark = True
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"]=config.gpu_id

    #IMPORT MODEL dan load bobot
    print("IMPORT ARSITEKTUR DL DAN COMPILE")
    model_cls = load_model_class(model_name)
    model = model_cls(config, device=config.gpu_device).to(config.gpu_device, dtype=config.dtype)
    model.load_state_dict(torch.load(config.logdir / 'best_model.pth', map_location=config.gpu_device))

    for route in routes:
        config.select_route = [route]
        print(f"\n=== Test route: {route} ===")

        karr_dataset = KarrDataset(config=config, phase="train") # change to "test" when deploy
        split_dataset = SplitDataset(karr_dataset)
        test_set = split_dataset.test_set

        dataloader_test = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

        #test
        test_log = test(dataloader_test, model, config)

        #kosongkan cuda chace
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
