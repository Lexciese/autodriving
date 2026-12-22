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

from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from tqdm import tqdm

from ai23_model import ai23, ai23_wrapper
from xr20_model import xr20, xr20_wrapper
from ai33_model import ai33, ai33_wrapper

from preprocess_util import colorize_seg, colorize_logdepth
from preview_cam_util import build_preview_frame, get_rgb_frame
from a_dataloader import KarrDataset, SplitDataset
from config import GlobalConfig, select_logdir, set_seed

MODEL_REGISTRY = {
    "ai23": (ai23, ai23_wrapper, ("layer3", "block1")),
    "xr20": (xr20, xr20_wrapper, ("layer3", "block1")),
    "ai33": (ai33, ai33_wrapper, ("backbone", 3, 0)),
}

DIRECTION_SPECS = (
    ("neg_x", 0, -1),
    ("pos_x", 0, 1),
    ("pos_y", 1, 1),
    ("neg_y", 1, -1),
)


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


class SignedWaypointTarget:
    """Scalar target for one signed waypoint direction.

    The sign is applied before backpropagation so each direction gets its own
    gradient. LayerCAM's ReLU(gradient) then selects features supporting that
    signed direction.
    """

    def __init__(self, index=-1, dim=0, sign=1):
        self.index = index
        self.dim = dim
        self.sign = sign

    def __call__(self, output):
        if self.index is None:
            value = output[:, self.dim].sum()
        else:
            value = output[self.index, self.dim]
        return self.sign * value


class RawLatestFrameLayerCAM(LayerCAM):
    """LayerCAM using the latest frame and returning unnormalized maps.

    BaseCAM's default pipeline min-max normalizes every map. That is not valid
    here because the four directional maps must be compared in their original
    scales before taking an element-wise maximum.
    """

    def compute_cam_per_layer(self, input_tensor, targets, eigen_smooth):
        n_layers = len(self.target_layers)
        acts = self.activations_and_grads.activations
        grads = self.activations_and_grads.gradients
        if n_layers and len(acts) > n_layers:
            self.activations_and_grads.activations = acts[-n_layers:]
            self.activations_and_grads.gradients = grads[-n_layers:]
            try:
                return self._compute_raw_cam_per_layer(input_tensor, targets, eigen_smooth)
            finally:
                self.activations_and_grads.activations = acts
                self.activations_and_grads.gradients = grads
        return self._compute_raw_cam_per_layer(input_tensor, targets, eigen_smooth)

    def _compute_raw_cam_per_layer(self, input_tensor, targets, eigen_smooth):
        activations_list = [
            a.detach().cpu().numpy() for a in self.activations_and_grads.activations
        ]
        grads_list = [
            g.detach().cpu().numpy() for g in self.activations_and_grads.gradients
        ]
        target_size = self.get_target_width_height(input_tensor)
        cam_per_target_layer = []

        for i, target_layer in enumerate(self.target_layers):
            if i >= len(activations_list) or i >= len(grads_list):
                break
            cam = self.get_cam_image(
                input_tensor,
                target_layer,
                targets,
                activations_list[i],
                grads_list[i],
                eigen_smooth,
            )
            # LayerCAM's post-ReLU spatial map, kept at its native scale.
            cam = np.maximum(cam, 0)
            w, h = target_size
            cam = np.stack(
                [cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR) for img in cam],
                axis=0,
            )
            cam_per_target_layer.append(cam[:, None, :, :])
        return cam_per_target_layer

    def aggregate_multi_layers(self, cam_per_target_layer):
        # Keep maps raw: no min-max normalization here.
        cam_per_target_layer = np.concatenate(cam_per_target_layer, axis=1)
        cam_per_target_layer = np.maximum(cam_per_target_layer, 0)
        return np.mean(cam_per_target_layer, axis=1).astype(np.float32)


def directional_max_cam(cam, input_tensor, direction_targets):
    """Backpropagate each signed direction separately and combine post-ReLU.

    Returns the raw per-direction maps keyed by name and the element-wise
    maximum after a single final normalization for visualization.
    """
    raw_maps = {}
    for name, target in direction_targets:
        cam_map = cam(input_tensor, targets=[target])[0]
        raw_maps[name] = np.asarray(cam_map, dtype=np.float32)

    neg_x = raw_maps["neg_x"]
    pos_x = raw_maps["pos_x"]
    pos_y = raw_maps["pos_y"]
    neg_y = raw_maps["neg_y"]
    combined = np.maximum.reduce([neg_x, pos_x, pos_y, neg_y])
    combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
    combined = np.maximum(combined, 0.0)

    max_value = float(combined.max()) if combined.size else 0.0
    if max_value > 0.0:
        combined = combined / max_value
    return raw_maps, combined.astype(np.float32)


def test(data_loader, model, cam, direction_targets, config: GlobalConfig, mode="single"):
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

    if len(config.select_route) != 1:
        raise ValueError("preview requires exactly one select_route per call")
    route = config.select_route[0]

    save_dir = config.logdir / "offline_test"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_dir_log = save_dir
    save_path = save_dir_log / f'test_log_{"_".join(config.select_route)}.csv'
    pred_meta_path = save_dir_log / f'pred_meta_{"_".join(config.select_route)}.csv'
    video_path = save_dir_log / f"preview_video_layercam_{route}.avi"
    meta_rows = []

    save_frame = getattr(config, "save_cam_frame", True)
    save_hstack = getattr(config, "save_cam_hstack", True)
    image_weight = getattr(config, "cam_image_weight", 0.6)
    jpeg_opts = [cv2.IMWRITE_JPEG_QUALITY, 90]

    out_video = None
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
                _bev_raw_maps, bev_cam = directional_max_cam(
                    cam_bev, bev_deps[-1], direction_targets
                )
                _fro_raw_maps, fro_cam = directional_max_cam(
                    cam_fro, front_deps[-1], direction_targets
                )

            frame_name = data['filename'][0] if isinstance(data['filename'], (list, tuple)) else data['filename']
            frame_stem = Path(str(frame_name)).stem or f"batch_{batch_ke:05d}"

            rgb_front = get_rgb_frame(config, frame_stem, data['rgb'][-1])

            bev_base = lidar_bev_segcol if config.inputs == 'seg' else lidar_bev_depcol
            front_base = lidar_front_segcol if config.inputs == 'seg' else lidar_front_depcol
            bev_overlay = show_cam_on_image(bev_base.astype(np.float32) / 255.0, bev_cam, use_rgb=False, image_weight=image_weight)
            front_overlay = show_cam_on_image(front_base.astype(np.float32) / 255.0, fro_cam, use_rgb=False, image_weight=image_weight)

            if mode == "single":
                for tag, base_img, overlay in (("bev", bev_base, bev_overlay), ("front", front_base, front_overlay)):
                    if save_frame:
                        cv2.imwrite(str(save_dir / f"layercam_{tag}_{frame_stem}.jpg"), overlay, jpeg_opts)
                    if save_hstack:
                        cv2.imwrite(
                            str(save_dir / f"layercam_{tag}_hstack_{frame_stem}.jpg"),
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

            pred_wp_np = pred_wp[0].detach().cpu().numpy()
            gt_wp_np = gt_waypoints[0].detach().cpu().numpy()
            rp1_np = rp1[0].detach().cpu().numpy()
            rp2_np = rp2[0].detach().cpu().numpy()
            final_img = build_preview_frame(
                config, frame_stem, rgb_front,
                lidar_bev_segcol, lidar_bev_depcol, lidar_front_segcol, lidar_front_depcol,
                bev_overlay, front_overlay,
                rp1_np, rp2_np, pred_wp_np, gt_wp_np,
                total_metric, model_elapsed_time,
                float(data['velocity'].flatten()[0].item()),
                float(data['bearing_robot'].item()),
                float(data['lat_robot'].item()),
                float(data['lon_robot'].item()),
                float(data['rp1_lat'].item()),
                float(data['rp1_lon'].item()),
                float(data['rp2_lat'].item()),
                float(data['rp2_lon'].item()),
            )

            if mode == "video":
                if out_video is None:
                    out_video = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*'DIVX'),
                        config.fps,
                        (final_img.shape[1], final_img.shape[0]),
                    )
                out_video.write(np.uint8(final_img))
            else:
                cv2.imwrite(str(save_dir / f"preview_layercam_{frame_stem}.jpg"), final_img, jpeg_opts)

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

    if out_video is not None:
        out_video.release()

    return log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_REGISTRY, default=None)
    parser.add_argument("--logdir", type=Path, default=None)
    parser.add_argument("--route", action="append", metavar="ROUTE")
    parser.add_argument("--mode", choices=["single", "video"], default="single")
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--wp", default="-1")
    args = parser.parse_args()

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

    model_name = args.model or next(
        (name for name in MODEL_REGISTRY if logdir.name.startswith(name)), "ai23"
    )
    model_cls, wrapper_cls, target_attr = MODEL_REGISTRY[model_name]
    config.model = model_name
    print(f"Using model: {model_name}")
    print(f"Selected route(s): {routes}")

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

    target_layer_bev = [resolve_target_layer(base_model.bev_encoder_block, target_attr)]
    target_layer_fro = [resolve_target_layer(base_model.fro_encoder_block, target_attr)]
    reshape_transform = None
    if config.dtype in (torch.float16, torch.bfloat16):
        reshape_transform = lambda t: t.float()
    cam_bev = RawLatestFrameLayerCAM(model, target_layer_bev, reshape_transform=reshape_transform)
    cam_fro = RawLatestFrameLayerCAM(model, target_layer_fro, reshape_transform=reshape_transform)
    cam = [cam_bev, cam_fro]

    if args.wp == "all":
        wp_index = None
    else:
        try:
            wp_index = min(max(int(args.wp), -config.pred_len), config.pred_len - 1)
        except ValueError:
            parser.error(f"--wp must be an int or 'all', got: {args.wp}")
    direction_targets = [
        (name, SignedWaypointTarget(wp_index, dim, sign))
        for name, dim, sign in DIRECTION_SPECS
    ]
    print(
        f"Using waypoint target: wp={'all' if wp_index is None else wp_index}, "
        f"directions={','.join(name for name, _, _ in DIRECTION_SPECS)}"
    )

    for route in routes:
        config.select_route = [route]
        print(f"\n=== Preview route: {route} ===")

        karr_dataset = KarrDataset(config=config, phase="train") # change to "test" when deploy
        split_dataset = SplitDataset(karr_dataset)
        test_set = split_dataset.test_set

        if len(test_set) == 0:
            print(f"Skipping route {route}: empty test split")
            continue

        if args.mode == "single":
            sample_idx = args.index if args.index is not None else 50
            sample_idx = min(max(sample_idx, 0), len(test_set) - 1)
            print(f"Using test sample index {sample_idx} (test split size: {len(test_set)})")
            sample = test_set[sample_idx]
            dataloader_test = DataLoader([sample], batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
        else:
            print(f"Using full test split ({len(test_set)} frames)")
            dataloader_test = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

        test_log = test(dataloader_test, model, cam, direction_targets, config, mode=args.mode)

        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
