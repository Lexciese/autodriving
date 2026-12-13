import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')
import os
import argparse
from collections import OrderedDict
from pathlib import Path
import importlib.util
from typing import cast

import torch
import cv2
import time
import numpy as np
from torch.utils.data import DataLoader
import torch.nn.functional as F
torch.backends.cudnn.benchmark = True

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from tqdm import tqdm

from ai23_model import ai23, ai23_wrapper
from xr20_model import xr20, xr20_wrapper
from ai33_model import ai33, ai33_wrapper

from preprocess_util import colorize_seg, colorize_logdepth
from a_dataloader import KarrDataset, SplitDataset
from config import GlobalConfig, select_logdir, set_seed

MODEL_REGISTRY = {
    "ai23": (ai23, ai23_wrapper, "layer4"),
    "xr20": (xr20, xr20_wrapper, "layer4"),
    "ai33": (ai33, ai33_wrapper, ("backbone", 8)),
}


def resolve_target_layer(block, spec):
    if isinstance(spec, str):
        return getattr(block, spec)
    layer = block
    for part in spec:
        layer = layer[part] if isinstance(part, int) else getattr(layer, part)
    return layer

PRED_META_COLUMNS = [
    'batch', 'frame',
    'rp1_x_local', 'rp1_y_local', 'rp2_x_local', 'rp2_y_local',
    'rp1_lat', 'rp1_lon', 'rp2_lat', 'rp2_lon',
    'robot_bearing', 'robot_lat', 'robot_lon',
    'model_fps', 'fps',
]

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


class WaypointTarget:
    def __init__(self, index=-1, dim=None):
        self.index = index
        self.dim = dim

    def __call__(self, output):
        if self.dim is None:
            return output[self.index, :].sum()
        return output[self.index, self.dim]


class LatestFrameGradCAM(GradCAM):
    def compute_cam_per_layer(self, input_tensor, targets, eigen_smooth):
        n_layers = len(self.target_layers)
        acts = self.activations_and_grads.activations
        grads = self.activations_and_grads.gradients
        if n_layers and len(acts) > n_layers:
            self.activations_and_grads.activations = acts[-n_layers:]
            self.activations_and_grads.gradients = grads[-n_layers:]
            try:
                return super().compute_cam_per_layer(input_tensor, targets, eigen_smooth)
            finally:
                self.activations_and_grads.activations = acts
                self.activations_and_grads.gradients = grads
        return super().compute_cam_per_layer(input_tensor, targets, eigen_smooth)


def test(data_loader, model, cam, target, config: GlobalConfig):
    cam_bev, cam_fro = cam
    score = {
        'total_metric': AverageMeter(),
        'wp_metric': AverageMeter()
    }

    log = OrderedDict([
        ('batch', []),
        ('test_metric', []),
        ('test_wp_metric', []),
        ('model_elapsed_time', []),
    ])
    batch_ke = 1

    save_dir = config.logdir / "offline_test"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_dir_log = save_dir
    save_path = save_dir_log / f'test_log_{"_".join(config.select_route)}.csv'
    pred_meta_path = save_dir_log / f'pred_meta_{"_".join(config.select_route)}.csv'
    meta_rows = []

    model.eval()

    with torch.no_grad():
        prog_bar = tqdm(total=len(data_loader))

        for data in data_loader:
            start_time = time.time()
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

            bev_seg_np = bev_segs[-1].detach().cpu().numpy()
            bev_dep_np = bev_deps[-1].detach().cpu().numpy()
            front_seg_np = front_segs[-1].detach().cpu().numpy()
            front_dep_np = front_deps[-1].detach().cpu().numpy()

            colmap = config.SEG_CLASSES['colors']
            lidar_bev_segcol = np.asarray(colorize_seg(bev_seg_np, colmap), dtype=np.uint8)
            lidar_bev_depcol = np.asarray(colorize_logdepth(bev_dep_np), dtype=np.uint8)
            lidar_front_segcol = np.asarray(colorize_seg(front_seg_np, colmap), dtype=np.uint8)
            lidar_front_depcol = np.asarray(colorize_logdepth(front_dep_np), dtype=np.uint8)
            lidar_bev_segcol = cv2.cvtColor(lidar_bev_segcol, cv2.COLOR_RGB2BGR)
            lidar_bev_depcol = cv2.cvtColor(lidar_bev_depcol, cv2.COLOR_RGB2BGR)
            lidar_front_segcol = cv2.cvtColor(lidar_front_segcol, cv2.COLOR_RGB2BGR)
            lidar_front_depcol = cv2.cvtColor(lidar_front_depcol, cv2.COLOR_RGB2BGR)

            # forward pass
            model_input = [bev_segs, bev_deps, front_segs, front_deps, rp1, rp2, gt_velocity]
            model.set_inputs(*model_input)
            model_start_time = time.time()
            pred_wp = model(model_input)
            model_elapsed_time = time.time() - model_start_time

            with torch.enable_grad():
                bev_cam = cam_bev(bev_deps[-1], targets=[target])[0]
                fro_cam = cam_fro(front_deps[-1], targets=[target])[0]

            frame_name = data['filename'][0] if isinstance(data['filename'], (list, tuple)) else data['filename']
            frame_stem = Path(str(frame_name)).stem or f"batch_{batch_ke:05d}"

            bev_base = lidar_bev_segcol if config.inputs == 'seg' else lidar_bev_depcol
            front_base = lidar_front_segcol if config.inputs == 'seg' else lidar_front_depcol

            save_frame = getattr(config, "save_cam_frame", True)
            save_hstack = getattr(config, "save_cam_hstack", True)
            image_weight = getattr(config, "cam_image_weight", 0.6)
            jpeg_opts = [cv2.IMWRITE_JPEG_QUALITY, 90]

            for tag, base_img, cam_map in (("bev", bev_base, bev_cam), ("front", front_base, fro_cam)):
                if not (save_frame or save_hstack):
                    continue

                overlay = show_cam_on_image(base_img.astype(np.float32) / 255.0, cam_map, use_rgb=False, image_weight=image_weight)

                if save_frame:
                    cv2.imwrite(str(save_dir / f"gradcam_{tag}_{frame_stem}.jpg"), overlay, jpeg_opts)
                if save_hstack:
                    cv2.imwrite(
                        str(save_dir / f"gradcam_{tag}_hstack_{frame_stem}.jpg"),
                        np.hstack([base_img, overlay]),
                        jpeg_opts,
                    )

            #compute metric
            metric_wp = F.l1_loss(pred_wp, gt_waypoints)
            total_metric = metric_wp.item()

            score['total_metric'].update(total_metric)
            score['wp_metric'].update(metric_wp.item())

            #update visualisasi progress bar
            postfix = OrderedDict([
                ('te_total_m', score['total_metric'].avg),
                ('te_wp_m', score['wp_metric'].avg)
            ])

            #simpan history test ke file csv, ambil dari hasil kalkulasi metric langsung, jangan dari averagemeter
            log['batch'].append(batch_ke)
            log['test_metric'].append(total_metric)
            log['test_wp_metric'].append(metric_wp.item())
            log['model_elapsed_time'].append(model_elapsed_time)

            # pd.DataFrame(log).to_csv(save_path, index=False)

            #simpan metadata prediksi ke satu csv, satu baris per frame
            elapsed_time = time.time() - start_time #hitung elapsedtime
            meta_rows.append({
                'batch': batch_ke,
                'frame': frame_name,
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
                'model_fps': float(1/model_elapsed_time),
                'fps': float(1/elapsed_time),
            })
            # pd.DataFrame(meta_rows, columns=PRED_META_COLUMNS).to_csv(pred_meta_path, index=False)

            batch_ke += 1
            prog_bar.set_postfix(postfix)
            prog_bar.update(1)
        prog_bar.close()

        #ketika semua sudah selesai, hitung rata2 performa pada log
        log['batch'].append("avg")
        log['test_metric'].append(np.mean(log['test_metric']))
        log['test_wp_metric'].append(np.mean(log['test_wp_metric']))
        log['model_elapsed_time'].append(np.mean(log['model_elapsed_time']))

        #ketika semua sudah selesai, hitung VARIANCE performa pada log
        log['batch'].append("stddev")
        log['test_metric'].append(np.std(log['test_metric'][:-1]))
        log['test_wp_metric'].append(np.std(log['test_wp_metric'][:-1]))
        log['model_elapsed_time'].append(np.std(log['model_elapsed_time'][:-1]))

        #paste ke csv file
        # pd.DataFrame(log).to_csv(save_path, index=False)

    return log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_REGISTRY, default=None)
    parser.add_argument("--index", type=int)
    parser.add_argument("--wp", type=int, default=-1)
    parser.add_argument("--dim", choices=["x", "y", "both"], default="both")
    args = parser.parse_args()

    # Load default config
    config: GlobalConfig = GlobalConfig()

    # Load config from the selected log run
    logdir = select_logdir()
    config_path = logdir / "config.py"
    spec = importlib.util.spec_from_file_location("config", config_path)
    log_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(log_config)
    config = cast(GlobalConfig, log_config.GlobalConfig())
    config.logdir = logdir
    # config.select_route = ["ringroad-711", "ugm_baru", "selatan", "utara"]
    config.select_route = ["ugm_baru"]

    model_name = args.model or next(
        (name for name in MODEL_REGISTRY if logdir.name.startswith(name)), "ai23"
    )
    model_cls, wrapper_cls, target_attr = MODEL_REGISTRY[model_name]
    print(f"Using model: {model_name}")

    set_seed(getattr(config, "seed", 42))

    torch.backends.cudnn.benchmark = True
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"]=config.gpu_id

    #IMPORT MODEL dan load bobot
    print("IMPORT ARSITEKTUR DL DAN COMPILE")
    base_model = model_cls(config, device=config.gpu_device).to(config.gpu_device, dtype=config.dtype)
    base_model.load_state_dict(torch.load(config.logdir / 'best_model.pth', map_location=config.gpu_device))
    model = wrapper_cls(base_model).to(config.gpu_device, dtype=config.dtype)
    model.eval()

    karr_dataset = KarrDataset(config=config, phase="train") # change to "test" when deploy
    split_dataset = SplitDataset(karr_dataset)
    total_len = split_dataset.total_len
    train_set   = split_dataset.train_set
    val_set     = split_dataset.val_set
    test_set    = split_dataset.test_set

    if len(test_set) == 0:
        raise RuntimeError("Test split is empty; cannot run the CAM preview.")
    if args.index is not None:
        sample_idx = args.index
    else:
        sample_idx = 50
    sample_idx = min(max(sample_idx, 0), len(test_set) - 1)
    print(f"Using test sample index {sample_idx} (test split size: {len(test_set)})")

    sample = test_set[sample_idx]
    dataloader_test = DataLoader([sample], batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    target_layer_bev = [resolve_target_layer(base_model.bev_encoder_block, target_attr)]
    target_layer_fro = [resolve_target_layer(base_model.fro_encoder_block, target_attr)]
    reshape_transform = None
    if config.dtype in (torch.float16, torch.bfloat16):
        reshape_transform = lambda t: t.float()
    cam_bev = LatestFrameGradCAM(model, target_layer_bev, reshape_transform=reshape_transform)
    cam_fro = LatestFrameGradCAM(model, target_layer_fro, reshape_transform=reshape_transform)
    cam = [cam_bev, cam_fro]

    wp_index = min(max(args.wp, -config.pred_len), config.pred_len - 1)
    target_dim = {"x": 0, "y": 1, "both": None}[args.dim]
    target = WaypointTarget(wp_index, target_dim)
    print(f"Using waypoint target: wp={wp_index}, dim={args.dim}")

    test_log = test(dataloader_test, model, cam, target, config)

    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
