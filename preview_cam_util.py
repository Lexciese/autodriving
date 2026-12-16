import cv2
import numpy as np
from PIL import Image, ImageDraw

from preprocess_util import plot_lidbev_rpwp, plot_lidfront_rpwp


def get_rgb_frame(config, frame_name, rgb_last):
    route = config.select_route[0]
    rgb_path = config.datadir / route / "camera" / "rgb" / f"{frame_name}.png"
    rgb = cv2.imread(str(rgb_path))
    if rgb is not None:
        return rgb
    if hasattr(rgb_last, "detach"):
        t = rgb_last.detach().cpu()
        if t.dim() == 4:
            t = t[0]
        arr = t.permute(1, 2, 0).numpy()
    else:
        arr = np.asarray(rgb_last)
        if arr.ndim == 3 and arr.shape[0] == 3:
            arr = np.transpose(arr, (1, 2, 0))
    return np.clip(arr, 0, 255).astype(np.uint8)


def _project(config, points, front=False):
    fn = plot_lidfront_rpwp if front else plot_lidbev_rpwp
    projected = []
    for xy in points:
        x_frame, y_frame = fn(config, float(xy[0]), float(xy[1]))
        projected.append((int(x_frame), int(y_frame)))
    return projected


def _draw_markers(img, rp_pts, pred_pts, gt_pts):
    out = img.copy()
    for p in rp_pts:
        cv2.circle(out, p, 3, (255, 255, 255), 2)
    for p in pred_pts:
        cv2.circle(out, p, 2, (255, 255, 255), -1)
    for p in gt_pts:
        cv2.circle(out, p, 2, (0, 255, 255), -1)
    return out


def build_preview_frame(config, frame_name, rgb_front,
                        bev_seg, bev_dep, front_seg, front_dep,
                        bev_cam_overlay, front_cam_overlay,
                        rp1_np, rp2_np, pred_wp_np, gt_wp_np,
                        total_metric, model_elapsed_time,
                        speed, bearing, lat_robot, lon_robot,
                        rp1_lat, rp1_lon, rp2_lat, rp2_lon):
    rp_list = [np.asarray(rp1_np), np.asarray(rp2_np)]
    pred_wp_np = np.asarray(pred_wp_np)
    gt_wp_np = np.asarray(gt_wp_np)

    rp_bev = _project(config, rp_list)
    rp_fro = _project(config, rp_list, front=True)
    wp_bev = _project(config, pred_wp_np)
    wp_fro = _project(config, pred_wp_np, front=True)
    gt_bev = _project(config, gt_wp_np)
    gt_fro = _project(config, gt_wp_np, front=True)

    bev_seg_wprp = _draw_markers(bev_seg, rp_bev, wp_bev, gt_bev)
    front_seg_wprp = _draw_markers(front_seg, rp_fro, wp_fro, gt_fro)
    bev_cam_wprp = _draw_markers(bev_cam_overlay, rp_bev, wp_bev, gt_bev)
    front_cam_wprp = _draw_markers(front_cam_overlay, rp_fro, wp_fro, gt_fro)

    left_w = 1024
    rgb_h = int(rgb_front.shape[0] * (left_w / rgb_front.shape[1]))
    rgb_scaled = cv2.resize(rgb_front, (left_w, rgb_h), interpolation=cv2.INTER_LINEAR)

    front_lidar_h = int(front_seg.shape[0] * (left_w / front_seg.shape[1]))
    front_seg_scaled = cv2.resize(front_seg_wprp, (left_w, front_lidar_h), interpolation=cv2.INTER_LINEAR)
    front_dep_scaled = cv2.resize(front_dep, (left_w, front_lidar_h), interpolation=cv2.INTER_LINEAR)
    front_cam_scaled = cv2.resize(front_cam_wprp, (left_w, front_lidar_h), interpolation=cv2.INTER_LINEAR)

    left_column = np.concatenate((rgb_scaled, front_seg_scaled, front_dep_scaled, front_cam_scaled), axis=0)
    total_h = left_column.shape[0]

    bev_stack_raw = np.concatenate((bev_seg_wprp, bev_dep, bev_cam_wprp), axis=0)
    bev_target_w = int(bev_stack_raw.shape[1] * (total_h / bev_stack_raw.shape[0]))
    bev_column = cv2.resize(bev_stack_raw, (bev_target_w, total_h), interpolation=cv2.INTER_LINEAR)

    frame_display = frame_name[:-4] if frame_name.endswith(".yml") else frame_name
    telemetry_lines = [
        ("INPUT", ""),
        (f"File Name: {frame_display}.yml", ""),
        (f"Speed: {format(np.round(speed, 3), '.3f')} km/h", ""),
        (f"Bearing: {format(np.round(bearing, 3), '.3f')}", ""),
        (f"Robot Lat: {format(np.round(lat_robot, 6), '.6f')}", ""),
        (f"Robot Lon: {format(np.round(lon_robot, 6), '.6f')}", ""),
        (f"Rp1 Lat: {format(np.round(rp1_lat, 6), '.6f')}", ""),
        (f"Rp1 Lon: {format(np.round(rp1_lon, 6), '.6f')}", ""),
        (f"Rp2 Lat: {format(np.round(rp2_lat, 6), '.6f')}", ""),
        (f"Rp2 Lon: {format(np.round(rp2_lon, 6), '.6f')}", ""),
        ("", ""),
        ("Keterangan: ", ""),
        ("White: Prediction", (255, 255, 255, 255)),
        ("Yellow: Ground Truth", (255, 255, 0, 255)),
        ("", ""),
        ("OUTPUT", ""),
    ]
    for wp_idx in range(min(3, pred_wp_np.shape[0])):
        txt_wp = f"Wp{wp_idx+1} Pred: x: {format(np.round(pred_wp_np[wp_idx][0], 3), '.3f')} | y: {format(np.round(pred_wp_np[wp_idx][1], 3), '.3f')}"
        telemetry_lines.append((txt_wp, (255, 255, 255, 255)))
        if wp_idx < gt_wp_np.shape[0]:
            txt_gt = f"Wp{wp_idx+1} GT: x: {format(np.round(gt_wp_np[wp_idx][0], 3), '.3f')} | y: {format(np.round(gt_wp_np[wp_idx][1], 3), '.3f')}"
            telemetry_lines.append((txt_gt, (255, 255, 0, 255)))
    telemetry_lines.extend([
        ("", ""),
        ("METRIC", ""),
        (f"L1 Loss: {format(np.round(total_metric, 4), '.4f')}", ""),
        (f"Model FPS: {format(np.round(1/model_elapsed_time, 3), '.3f')}", "")
    ])

    line_gap = min(22, int(rgb_h / (len(telemetry_lines) + 2)))
    overlay_w = 420
    overlay_h = (len(telemetry_lines) + 1) * line_gap
    overlay_pil = Image.new('RGBA', (overlay_w, overlay_h), (0, 0, 0, 128))
    draw = ImageDraw.Draw(overlay_pil)
    font = getattr(config, "fontx", None)
    x_offset = 12
    for idx, (line_text, line_color) in enumerate(telemetry_lines):
        if line_text:
            draw.text(
                (x_offset, 8 + idx * line_gap),
                line_text,
                font=font,
                fill=line_color if line_color else (255, 255, 255, 255),
            )

    left_column_pil = Image.fromarray(cv2.cvtColor(left_column, cv2.COLOR_BGR2RGB)).convert('RGBA')
    left_column_pil.paste(overlay_pil, (10, 10), overlay_pil)
    left_column = cv2.cvtColor(np.array(left_column_pil.convert('RGB')), cv2.COLOR_RGB2BGR)

    return np.concatenate((left_column, bev_column), axis=1)
