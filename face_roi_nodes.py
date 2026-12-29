"""Native Block-28 Face Probe + OpenCV DIS Optical-Flow Face-Only ROI Refinement nodes for MiniMax H3."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import folder_paths
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io

from . import probes as _probes
from . import timeline as _timeline
from .helpers import CATEGORY, PROBE_MODELS


def _h3_valid_frame_count(n_frames: int) -> int:
    """Snap frame count up to the nearest valid MiniMax H3 length (5 + 17*k)."""
    n = max(5, int(n_frames))
    rem = (n - 5) % 17
    return n if rem == 0 else n + (17 - rem)


def _smooth_1d_savgol(values: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    """Pure-NumPy Savitzky-Golay filter (zero scipy dependency) with edge reflection."""
    n = int(values.shape[0])
    win = int(window)
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)
    if win < 5:
        return values.copy()
    order = min(int(polyorder), win - 2)
    half = win // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    vand = np.vander(x, N=order + 1, increasing=True)
    pinv = np.linalg.pinv(vand)
    kernel = pinv[0]
    padded = np.pad(values.astype(np.float64), (half, half), mode="edge")
    return np.convolve(padded, kernel[::-1], mode="valid")


def _extract_probe_boxes(
    face_logits: torch.Tensor,
    n_frames: int,
    img_h: int,
    img_w: int,
    threshold: float = 0.45,
    holds: list[int] | None = None,
) -> tuple[list[tuple[float, float, float, float] | None], list[float]]:
    """Project Pass-1 Block-28 face logits `[T, rows, cols]` to per-frame pixel bboxes `(cx, cy, w, h)` + confidence."""
    probs = torch.sigmoid(face_logits.detach().float())
    t_p, rows, cols = int(probs.shape[0]), int(probs.shape[1]), int(probs.shape[2])
    if t_p <= 0 or rows <= 0 or cols <= 0 or n_frames <= 0:
        return [None] * n_frames, [0.0] * n_frames

    # Map probe temporal grid -> final frame timeline [0..n_frames-1]
    probs_3d = probs.unsqueeze(0).unsqueeze(0)  # [1, 1, T, R, C]
    up_r, up_c = max(rows * 4, 32), max(cols * 4, 32)
    probs_up = F.interpolate(probs_3d, size=(n_frames, up_r, up_c), mode="trilinear", align_corners=False)[0, 0]
    probs_np = probs_up.cpu().numpy()

    boxes: list[tuple[float, float, float, float] | None] = []
    confs: list[float] = []
    prev_center: tuple[float, float] | None = None
    sx = float(img_w) / float(up_c)
    sy = float(img_h) / float(up_r)

    for f_idx in range(n_frames):
        p = probs_np[f_idx]
        peak = float(p.max())
        if peak < float(threshold):
            boxes.append(None)
            confs.append(peak)
            continue
        # Adaptive half-peak mask bounded by threshold so tight face cores stay separated from neck/shoulders
        cut = max(float(threshold), peak * 0.72)
        mask_u8 = (p >= cut).astype(np.uint8)
        n_labels, labeled = cv2.connectedComponents(mask_u8, connectivity=8)
        n_comp = int(n_labels) - 1
        if n_comp <= 0:
            boxes.append(None)
            confs.append(peak)
            continue
        best_score = -1.0
        best_box = None
        best_conf = 0.0
        for cid in range(1, n_comp + 1):
            ys, xs = np.where(labeled == cid)
            if ys.size == 0:
                continue
            comp_vals = p[ys, xs]
            comp_peak = float(comp_vals.max())
            comp_sum = float(comp_vals.sum())
            # Weighted centroid in pixel coordinates
            w_norm = comp_vals / max(1e-6, comp_sum)
            cx = float((xs * w_norm).sum() + 0.5) * sx
            cy = float((ys * w_norm).sum() + 0.5) * sy
            bw = max(sx * 2.0, float(xs.max() - xs.min() + 1) * sx)
            bh = max(sy * 2.0, float(ys.max() - ys.min() + 1) * sy)
            # Prefer highest energy + proximity to prior tracked face to prevent multi-face hopping
            dist_pen = 1.0
            if prev_center is not None:
                dist = math.hypot(cx - prev_center[0], cy - prev_center[1]) / max(1.0, math.hypot(img_w, img_h))
                dist_pen = 1.0 / (1.0 + 4.0 * dist)
            score = comp_sum * comp_peak * dist_pen
            if score > best_score:
                best_score = score
                best_box = (cx, cy, bw, bh)
                best_conf = comp_peak
        boxes.append(best_box)
        confs.append(best_conf)
        if best_box is not None:
            prev_center = (best_box[0], best_box[1])

    return boxes, confs


def _detect_yolo_boxes(
    frames_u8: list[np.ndarray],
    yolo_path: str,
    conf_thresh: float = 0.35,
) -> tuple[list[tuple[float, float, float, float] | None], list[float]]:
    """Optional YOLO face detector when `ultralytics` and a bbox `.pt` model are present."""
    from ultralytics import YOLO

    model = YOLO(yolo_path)
    boxes: list[tuple[float, float, float, float] | None] = []
    confs: list[float] = []
    prev_center: tuple[float, float] | None = None
    img_h, img_w = frames_u8[0].shape[:2]
    diag = max(1.0, math.hypot(img_w, img_h))
    for frame in frames_u8:
        res = model.predict(frame, conf=conf_thresh, verbose=False)
        best_box = None
        best_conf = 0.0
        best_score = -1.0
        if res and len(res[0].boxes) > 0:
            xyxy = res[0].boxes.xyxy.cpu().numpy()
            scores = res[0].boxes.conf.cpu().numpy()
            for (x0, y0, x1, y1), sc in zip(xyxy, scores):
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                bw, bh = max(8.0, x1 - x0), max(8.0, y1 - y0)
                dist_pen = 1.0
                if prev_center is not None:
                    dist_pen = 1.0 / (1.0 + 4.0 * math.hypot(cx - prev_center[0], cy - prev_center[1]) / diag)
                val = float(sc) * dist_pen
                if val > best_score:
                    best_score = val
                    best_box = (float(cx), float(cy), float(bw), float(bh))
                    best_conf = float(sc)
        boxes.append(best_box)
        confs.append(best_conf)
        if best_box is not None:
            prev_center = (best_box[0], best_box[1])
    return boxes, confs


def _find_yunet_model() -> str | None:
    """Locate OpenCV YuNet ONNX (`face_detection_yunet_2023mar.onnx`) inside `models/h3_probes/` if present."""
    try:
        probe_dir = Path(folder_paths.models_dir) / "h3_probes"
        if probe_dir.is_dir():
            for cand in sorted(probe_dir.glob("*yunet*.onnx")):
                if cand.is_file() and cand.stat().st_size > 1024:
                    return str(cand)
    except Exception:
        pass
    return None


def _refine_boxes_with_yunet(
    frames_u8: list[np.ndarray],
    coarse_boxes: list[tuple[float, float, float, float] | None],
    coarse_confs: list[float],
    yunet_path: str | None = None,
    score_thresh: float = 0.40,
) -> tuple[list[tuple[float, float, float, float] | None], list[float], int]:
    """Two-stage refinement: tighten coarse Block-28 probe boxes using OpenCV YuNet inside each probe ROI.

    - Eliminates full-frame background false positives by constraining YuNet to the Stage-1 Block-28 ROI.
    - Adds a 1.25x chin-to-crown headroom factor on tight YuNet bboxes so hair/headbands stay framed.
    - On missed frames within a shot segment (e.g., extreme blur/turn), scales the coarse box by that
      segment's median YuNet-to-Block28 size ratio to prevent sudden zoom pops.
    """
    if not frames_u8 or not hasattr(cv2, "FaceDetectorYN"):
        return coarse_boxes, coarse_confs, 0
    model_path = yunet_path or _find_yunet_model()
    if not model_path or not Path(model_path).is_file():
        return coarse_boxes, coarse_confs, 0

    try:
        detector = cv2.FaceDetectorYN.create(model_path, "", (320, 320), float(score_thresh), 0.3, 5000)
    except Exception as exc:
        logging.warning("[MiniMaxH3FaceROICrop] YuNet unavailable (%s); using Stage-1 Block-28 boxes.", exc)
        return coarse_boxes, coarse_confs, 0

    n_frames = len(frames_u8)
    img_h, img_w = frames_u8[0].shape[:2]
    refined: list[tuple[float, float, float, float] | None] = list(coarse_boxes)
    ref_confs: list[float] = list(coarse_confs)
    matched_flags = [False] * n_frames
    ratios: list[float | None] = [None] * n_frames
    hits = 0

    for i in range(n_frames):
        cb = coarse_boxes[i]
        if cb is None:
            continue
        cx, cy, cw, ch = cb
        # Search ROI = 2.4x coarse box (clamped to image bounds, min 128px so YuNet sees full head context)
        half = max(64.0, max(cw, ch) * 1.20)
        rx0 = max(0, int(round(cx - half)))
        ry0 = max(0, int(round(cy - half)))
        rx1 = min(img_w, int(round(cx + half)))
        ry1 = min(img_h, int(round(cy + half)))
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 32 or rh < 32:
            continue
        roi_bgr = np.ascontiguousarray(frames_u8[i][ry0:ry1, rx0:rx1, ::-1])
        detector.setInputSize((rw, rh))
        _, dets = detector.detect(roi_bgr)
        if dets is None or len(dets) == 0:
            continue

        best_det = None
        best_score = -1.0
        coarse_r = max(24.0, max(cw, ch) * 0.70)
        for d in dets:
            bx, by, bw, bh = float(d[0]), float(d[1]), float(d[2]), float(d[3])
            sc = float(d[-1])
            if bw < 14.0 or bh < 14.0 or sc < float(score_thresh):
                continue
            dcx = rx0 + bx + 0.5 * bw
            dcy = ry0 + by + 0.5 * bh
            dist = math.hypot(dcx - cx, dcy - cy)
            if dist > coarse_r:
                continue
            # Prefer high confidence & proximity to Stage-1 center
            val = sc / (1.0 + 1.5 * (dist / coarse_r))
            if val > best_score:
                best_score = val
                # Slight upward center bias (-6% bh) + 1.25x headroom to include forehead/hair/headband
                best_det = (dcx, dcy - 0.06 * bh, bw * 1.25, bh * 1.25, sc)

        if best_det is not None:
            dcx, dcy, dbw, dbh, sc = best_det
            refined[i] = (dcx, dcy, dbw, dbh)
            ref_confs[i] = max(coarse_confs[i], sc)
            matched_flags[i] = True
            ratios[i] = float(np.clip(max(dbw, dbh) / max(16.0, max(cw, ch)), 0.25, 1.15))
            hits += 1

    if hits > 0:
        # Within each continuous shot segment, scale any YuNet-missed coarse boxes by that segment's median ratio
        for seg_s, seg_e in _detect_shot_segments(frames_u8):
            seg_ratios = [ratios[j] for j in range(seg_s, seg_e) if ratios[j] is not None]
            if not seg_ratios:
                continue
            med_r = float(np.median(seg_ratios))
            for j in range(seg_s, seg_e):
                if not matched_flags[j] and refined[j] is not None:
                    cx, cy, cw, ch = refined[j]
                    refined[j] = (cx, cy, max(20.0, cw * med_r), max(20.0, ch * med_r))

    return refined, ref_confs, hits


def _detect_shot_segments(frames_u8: list[np.ndarray], cut_thresh: float = 26.0) -> list[tuple[int, int]]:
    """Split frames into continuous shot segments `[start, end)` so close-up boxes never leak across cuts."""
    n = len(frames_u8)
    if n <= 1:
        return [(0, n)]
    thumbs = [cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames_u8]
    cuts = [0]
    for i in range(1, n):
        diff = float(np.mean(np.abs(thumbs[i] - thumbs[i - 1])))
        if diff >= float(cut_thresh):
            cuts.append(i)
    cuts.append(n)
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1) if cuts[k + 1] > cuts[k]]


def _stabilize_track_with_dis_flow(
    frames_u8: list[np.ndarray],
    raw_boxes: list[tuple[float, float, float, float] | None],
    confs: list[float],
    pad_ratio: float = 1.8,
    smooth_window: int = 9,
) -> tuple[list[list[int]], list[float]]:
    """Shot-segmented DIS optical flow + Savitzky-Golay face tracker -> `(boxes, per_frame_face_px)`."""
    n_frames = len(frames_u8)
    img_h, img_w = frames_u8[0].shape[:2]
    valid_idx = [i for i, b in enumerate(raw_boxes) if b is not None]
    if not valid_idx:
        return [], []

    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_u8]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    cx_arr = np.zeros(n_frames, dtype=np.float64)
    cy_arr = np.zeros(n_frames, dtype=np.float64)
    side_arr = np.zeros(n_frames, dtype=np.float64)
    face_px_arr = np.zeros(n_frames, dtype=np.float64)

    def _flow_step(src_i: int, dst_i: int, cur_cx: float, cur_cy: float, cur_side: float) -> tuple[float, float]:
        half = max(16.0, cur_side * 0.5)
        x0 = max(0, int(round(cur_cx - half)))
        y0 = max(0, int(round(cur_cy - half)))
        x1 = min(img_w, int(round(cur_cx + half)))
        y1 = min(img_h, int(round(cur_cy + half)))
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            return cur_cx, cur_cy
        # Pad search ROI by 25% so fast head movement stays inside the flow patch
        px = int(max(8, (x1 - x0) * 0.25))
        py = int(max(8, (y1 - y0) * 0.25))
        rx0, ry0 = max(0, x0 - px), max(0, y0 - py)
        rx1, ry1 = min(img_w, x1 + px), min(img_h, y1 + py)
        g0 = np.ascontiguousarray(grays[src_i][ry0:ry1, rx0:rx1])
        g1 = np.ascontiguousarray(grays[dst_i][ry0:ry1, rx0:rx1])
        flow = dis.calc(g0, g1, None)
        inner = flow[(y0 - ry0):(y1 - ry0), (x0 - rx0):(x1 - rx0)]
        if inner.size == 0:
            return cur_cx, cur_cy
        dx = float(np.median(inner[..., 0]))
        dy = float(np.median(inner[..., 1]))
        max_step = max(12.0, cur_side * 0.35)
        dx = float(np.clip(dx, -max_step, max_step))
        dy = float(np.clip(dy, -max_step, max_step))
        return cur_cx + dx, cur_cy + dy

    segments = _detect_shot_segments(frames_u8)
    global_anchor = max(valid_idx, key=lambda idx: confs[idx])
    for seg_s, seg_e in segments:
        seg_valid = [i for i in range(seg_s, seg_e) if raw_boxes[i] is not None]
        if not seg_valid:
            a_cx, a_cy, a_w, a_h = raw_boxes[global_anchor]
            cx_arr[seg_s:seg_e] = a_cx
            cy_arr[seg_s:seg_e] = a_cy
            face_px_arr[seg_s:seg_e] = max(a_w, a_h)
            side_arr[seg_s:seg_e] = max(a_w, a_h) * float(pad_ratio)
            continue
        anchor_i = max(seg_valid, key=lambda idx: confs[idx])
        a_cx, a_cy, a_w, a_h = raw_boxes[anchor_i]
        cx_arr[anchor_i] = a_cx
        cy_arr[anchor_i] = a_cy
        face_px_arr[anchor_i] = max(a_w, a_h)
        side_arr[anchor_i] = max(a_w, a_h) * float(pad_ratio)

        for step_dir in (1, -1):
            idx = anchor_i + step_dir
            while seg_s <= idx < seg_e:
                prev_i = idx - step_dir
                pred_cx, pred_cy = _flow_step(prev_i, idx, cx_arr[prev_i], cy_arr[prev_i], side_arr[prev_i])
                pred_side = side_arr[prev_i]
                pred_fpx = face_px_arr[prev_i]
                obs = raw_boxes[idx]
                if obs is not None:
                    o_cx, o_cy, o_w, o_h = obs
                    o_fpx = max(o_w, o_h)
                    o_side = o_fpx * float(pad_ratio)
                    alpha_obs = 0.55 if confs[idx] >= 0.75 else (0.30 if confs[idx] >= 0.55 else 0.18)
                    cx_arr[idx] = (1.0 - alpha_obs) * pred_cx + alpha_obs * o_cx
                    cy_arr[idx] = (1.0 - alpha_obs) * pred_cy + alpha_obs * o_cy
                    face_px_arr[idx] = 0.72 * pred_fpx + 0.28 * o_fpx
                    side_arr[idx] = 0.72 * pred_side + 0.28 * o_side
                else:
                    cx_arr[idx], cy_arr[idx] = pred_cx, pred_cy
                    face_px_arr[idx], side_arr[idx] = pred_fpx, pred_side
                idx += step_dir

        seg_len = seg_e - seg_s
        if seg_len >= 5:
            cx_arr[seg_s:seg_e] = _smooth_1d_savgol(cx_arr[seg_s:seg_e], int(smooth_window), polyorder=2)
            cy_arr[seg_s:seg_e] = _smooth_1d_savgol(cy_arr[seg_s:seg_e], int(smooth_window), polyorder=2)
            side_arr[seg_s:seg_e] = _smooth_1d_savgol(side_arr[seg_s:seg_e], int(smooth_window), polyorder=2)
            face_px_arr[seg_s:seg_e] = _smooth_1d_savgol(face_px_arr[seg_s:seg_e], int(smooth_window), polyorder=2)

    min_side = 64.0
    max_side = float(min(img_h, img_w))
    out_boxes: list[list[int]] = []
    for i in range(n_frames):
        side = int(round(float(np.clip(side_arr[i], min_side, max_side))))
        side = max(32, side - (side % 2))
        half = side // 2
        cx = int(round(float(np.clip(cx_arr[i], half, img_w - half))))
        cy = int(round(float(np.clip(cy_arr[i], half, img_h - half))))
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(img_w, x0 + side)
        y1 = min(img_h, y0 + side)
        x0 = max(0, x1 - side)
        y0 = max(0, y1 - side)
        out_boxes.append([int(x0), int(y0), int(x1), int(y1)])
    return out_boxes, [float(v) for v in face_px_arr]


def _elliptical_feather_mask(bh: int, bw: int, feather_ratio: float = 0.18) -> np.ndarray:
    """Smooth elliptical alpha mask in `[0, 1]` with cosine border roll-off and strict zero edges."""
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    ny = (yy - (bh - 1) * 0.5) / max(1.0, (bh - 1) * 0.5)
    nx = (xx - (bw - 1) * 0.5) / max(1.0, (bw - 1) * 0.5)
    r = np.sqrt(nx * nx + ny * ny)
    f = float(np.clip(feather_ratio, 0.04, 0.48))
    r_in = max(0.05, 1.0 - 2.0 * f)
    r_out = 0.98
    u = np.clip((r - r_in) / max(1e-4, r_out - r_in), 0.0, 1.0)
    alpha = 0.5 * (1.0 + np.cos(np.pi * u))
    alpha[r >= r_out] = 0.0
    return alpha.astype(np.float32)


def _match_patch_color(
    ref_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    alpha: np.ndarray,
    mode: str = "lab_mean_std",
) -> np.ndarray:
    """Match refined crop tone to original patch along the border transition ring to eliminate seams."""
    if mode == "off":
        return ref_rgb
    ring = (alpha > 0.05) & (alpha < 0.85)
    if int(ring.sum()) < 32:
        ring = alpha > 0.10
    if int(ring.sum()) < 16:
        return ref_rgb

    if mode == "lab_mean_std":
        orig_lab = cv2.cvtColor(np.clip(orig_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(np.clip(ref_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        out_lab = ref_lab.copy()
        for ch in range(3):
            o_vals = orig_lab[..., ch][ring]
            r_vals = ref_lab[..., ch][ring]
            o_m, o_s = float(o_vals.mean()), float(o_vals.std())
            r_m, r_s = float(r_vals.mean()), float(r_vals.std())
            scale = float(np.clip(o_s / max(1.0, r_s), 0.82, 1.22)) if ch == 0 else float(np.clip(o_s / max(1.0, r_s), 0.85, 1.18))
            out_lab[..., ch] = (ref_lab[..., ch] - r_m) * scale + o_m
        out_u8 = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        return out_u8.astype(np.float32) / 255.0

    # gain_bias in RGB
    out = ref_rgb.copy()
    for ch in range(3):
        o_m = float(orig_rgb[..., ch][ring].mean())
        r_m = float(ref_rgb[..., ch][ring].mean())
        o_s = float(orig_rgb[..., ch][ring].std())
        r_s = float(ref_rgb[..., ch][ring].std())
        scale = float(np.clip(o_s / max(1e-3, r_s), 0.85, 1.18))
        out[..., ch] = (ref_rgb[..., ch] - r_m) * scale + o_m
    return np.clip(out, 0.0, 1.0)


def _flow_lock_patch(ref_rgb: np.ndarray, orig_rgb: np.ndarray, dis_inst) -> np.ndarray:
    """Low-frequency DIS residual alignment locking refined facial features to source head & lip motion."""
    bh, bw = orig_rgb.shape[:2]
    if bh < 24 or bw < 24:
        return ref_rgb
    o_gray = np.ascontiguousarray(cv2.cvtColor(np.clip(orig_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY))
    r_gray = np.ascontiguousarray(cv2.cvtColor(np.clip(ref_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY))
    # Flow from orig -> ref gives sampling offsets in ref for each pixel in orig
    flow = dis_inst.calc(o_gray, r_gray, None)
    sigma_s = max(2.0, min(bh, bw) * 0.06)
    ksize = int(round(sigma_s * 4.0)) | 1
    fx = cv2.GaussianBlur(flow[..., 0], (ksize, ksize), sigma_s)
    fy = cv2.GaussianBlur(flow[..., 1], (ksize, ksize), sigma_s)
    max_disp = max(2.0, min(bh, bw) * 0.035)
    fx = np.clip(fx, -max_disp, max_disp)
    fy = np.clip(fy, -max_disp, max_disp)
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    map_x = (xx + fx).astype(np.float32)
    map_y = (yy + fy).astype(np.float32)
    warped = cv2.remap(ref_rgb.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(warped, 0.0, 1.0)


def _strip_fullframe_conds(conditioning):
    """Keep text prompt embeddings, strip full-frame keyframes/video refs, and tag Pass-3 LoRA routing."""
    cleaned = []
    for emb, meta in conditioning:
        opts = dict(meta)
        opts.pop("minimax_keyframes", None)
        opts["_h3_force_pass_id"] = 3
        if "minimax_refs" in opts and isinstance(opts["minimax_refs"], list):
            opts["minimax_refs"] = [r for r in opts["minimax_refs"] if isinstance(r, dict) and r.get("kind") == "image"]
            if not opts["minimax_refs"]:
                opts.pop("minimax_refs", None)
        cleaned.append([emb, opts])
    return cleaned


def _find_yolo_bbox_models() -> list[str]:
    found = ["auto"]
    try:
        bbox_dir = Path(folder_paths.models_dir) / "ultralytics" / "bbox"
        if bbox_dir.is_dir():
            for p in sorted(bbox_dir.glob("*.pt")):
                found.append(p.name)
    except Exception:
        pass
    return found


class MiniMaxH3FaceROICrop(io.ComfyNode):
    """Track small faces via Block-28 Face Probe + OpenCV DIS flow, crop at high token density, and emit H3 img2img AV latent."""

    @classmethod
    def define_schema(cls):
        raw_probes = folder_paths.get_filename_list(PROBE_MODELS) if PROBE_MODELS in folder_paths.folder_names_and_paths else []
        probes = ["none"] + [p for p in raw_probes if p.lower().endswith(".safetensors")]
        default_face = next((p for p in probes if "face" in p.lower()), "none")
        return io.Schema(
            node_id="MiniMaxH3FaceROICrop",
            display_name="MiniMax H3 Face ROI Crop (Probe + DIS Flow)",
            category=CATEGORY,
            description=(
                "Detects and tracks small faces (< min_face_px) using Pass-1 Block-28 Face Probe + OpenCV DIS optical "
                "flow (works on photoreal & 90s anime with zero extra pip installs; optional YOLO bbox fallback). "
                "Auto-skips in 0s when faces are already close-up or disabled."
            ),
            inputs=[
                io.Image.Input("images"),
                io.Vae.Input("vae"),
                io.Conditioning.Input("conditioning"),
                io.Boolean.Input("enabled", default=True),
                io.Combo.Input(
                    "detector",
                    options=["auto (probe_then_yolo)", "h3_face_probe", "yolo_bbox"],
                    default="auto (probe_then_yolo)",
                ),
                io.Int.Input(
                    "min_face_px",
                    default=160,
                    min=48,
                    max=512,
                    step=8,
                    tooltip="Auto-skip ROI pass when the tracked face is already >= min_face_px wide/tall.",
                ),
                io.Int.Input(
                    "crop_size",
                    default=512,
                    min=256,
                    max=768,
                    step=32,
                    tooltip="Square crop resolution encoded for H3 refinement (512 = 16x16 DiT tokens dedicated solely to the face, ~25-35s on 8 GB).",
                ),
                io.Float.Input(
                    "pad_ratio",
                    default=1.8,
                    min=1.2,
                    max=3.0,
                    step=0.1,
                    tooltip="Context padding multiplier around the face box (includes hair, forehead, chin, and neck).",
                ),
                io.Int.Input(
                    "smooth_window",
                    default=9,
                    min=3,
                    max=31,
                    step=2,
                    optional=True,
                    tooltip="Savitzky-Golay temporal smoothing window for stabilized crop trajectories.",
                ),
                io.String.Input("hold_map", default="", optional=True),
                io.Float.Input(
                    "probe_threshold",
                    default=0.45,
                    min=0.10,
                    max=0.90,
                    step=0.05,
                    optional=True,
                ),
                io.Combo.Input("face_probe", options=probes, default=default_face, optional=True),
                io.Combo.Input("yolo_model", options=_find_yolo_bbox_models(), default="auto", optional=True),
                io.Latent.Input(
                    "source_samples",
                    optional=True,
                    tooltip="Optional Pass-1 AV latent so real speech audio is passed through (locked with mask=0) to preserve exact lip-sync during face refinement.",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="samples"),
                io.Conditioning.Output(display_name="conditioning"),
                io.String.Output(display_name="roi_plan"),
                io.Image.Output(display_name="crop_preview"),
            ],
        )

    @classmethod
    @torch.no_grad()
    def execute(
        cls,
        images,
        vae,
        conditioning,
        enabled=True,
        detector="auto (probe_then_yolo)",
        min_face_px=160,
        crop_size=512,
        pad_ratio=1.8,
        smooth_window=9,
        hold_map="",
        probe_threshold=0.45,
        face_probe="none",
        yolo_model="auto",
        source_samples=None,
    ):
        n_frames, img_h, img_w, _ = (int(d) for d in images.shape)
        c_size = max(256, int(crop_size) - (int(crop_size) % 32))
        clean_cond = _strip_fullframe_conds(conditioning)

        def _make_skip(reason: str):
            dummy_vid = torch.zeros((1, 24, 2, c_size // 16, c_size // 16), dtype=torch.float32)
            dummy_aud = torch.zeros((1, 32, 2, _timeline._audio_latent_t(5)), dtype=torch.float32)
            zero_mask = NestedTensor((torch.zeros_like(dummy_vid), torch.zeros_like(dummy_aud)))
            plan = json.dumps({"skip": True, "reason": reason, "orig_frames": n_frames, "orig_hw": [img_h, img_w]})
            logging.info("[MiniMaxH3FaceROICrop] Skipping Face ROI pass: %s", reason)
            return io.NodeOutput(
                {"samples": NestedTensor((dummy_vid, dummy_aud)), "noise_mask": zero_mask},
                clean_cond,
                plan,
                images[:1],
            )

        if not enabled:
            return _make_skip("disabled")

        frames_np = (images.detach().cpu().float().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        frames_list = [frames_np[i] for i in range(n_frames)]

        holds = None
        if isinstance(hold_map, str) and hold_map.strip().startswith("{"):
            try:
                hd = json.loads(hold_map)
                if isinstance(hd, dict) and hd.get("holds"):
                    holds = [int(h) for h in hd["holds"]]
            except Exception:
                holds = None

        raw_boxes: list[tuple[float, float, float, float] | None] = [None] * n_frames
        confs: list[float] = [0.0] * n_frames
        used_det = "none"

        if detector in ("auto (probe_then_yolo)", "h3_face_probe"):
            p_entry = _probes.get_pass1_probes()
            f_map = p_entry.get("face_map") if isinstance(p_entry, dict) else None
            if torch.is_tensor(f_map) and f_map.ndim == 3:
                raw_boxes, confs = _extract_probe_boxes(
                    f_map, n_frames, img_h, img_w, threshold=float(probe_threshold), holds=holds,
                )
                used_det = "h3_face_probe"
                raw_boxes, confs, yunet_hits = _refine_boxes_with_yunet(frames_list, raw_boxes, confs)
                if yunet_hits > 0:
                    used_det = f"h3_face_probe+yunet({yunet_hits}/{n_frames}f)"

        valid_ratio = sum(1 for b in raw_boxes if b is not None) / max(1, n_frames)
        if valid_ratio < 0.15 and detector in ("auto (probe_then_yolo)", "yolo_bbox"):
            yolo_path = None
            try:
                bbox_dir = Path(folder_paths.models_dir) / "ultralytics" / "bbox"
                if yolo_model and yolo_model != "auto":
                    y_str = str(yolo_model).strip()
                    if "\x00" not in y_str and "/" not in y_str and "\\" not in y_str and ".." not in y_str:
                        cand_yolo = (bbox_dir / y_str).resolve()
                        if cand_yolo.is_file() and cand_yolo.is_relative_to(bbox_dir.resolve()):
                            yolo_path = str(cand_yolo)
                elif bbox_dir.is_dir():
                    cands = [p for p in sorted(bbox_dir.glob("*.pt")) if "face" in p.name.lower()]
                    if cands:
                        yolo_path = str(cands[0])
                if yolo_path:
                    raw_boxes, confs = _detect_yolo_boxes(frames_list, yolo_path)
                    used_det = f"yolo:{Path(yolo_path).name}"
                    valid_ratio = sum(1 for b in raw_boxes if b is not None) / max(1, n_frames)
            except Exception as exc:
                logging.warning("[MiniMaxH3FaceROICrop] Optional YOLO detector unavailable: %s", exc)

        if valid_ratio < 0.15:
            return _make_skip(f"no face detected (detector={used_det}, valid={valid_ratio:.0%})")

        boxes, face_px_list = _stabilize_track_with_dis_flow(
            frames_list, raw_boxes, confs, pad_ratio=float(pad_ratio), smooth_window=int(smooth_window),
        )
        if not boxes:
            return _make_skip("tracking produced empty trajectory")
        small_frames = [i for i, fpx in enumerate(face_px_list) if raw_boxes[i] is not None and fpx < float(min_face_px)]
        median_face_px = float(np.median([face_px_list[i] for i in small_frames])) if small_frames else float(np.median(face_px_list))
        if len(small_frames) < max(3, int(n_frames * 0.08)):
            return _make_skip(
                f"face already large (min/med={min(face_px_list):.0f}/{median_face_px:.0f}px >= min_face_px={int(min_face_px)})"
            )

        crops = []
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            patch = frames_list[i][y0:y1, x0:x1]
            resized = cv2.resize(patch, (c_size, c_size), interpolation=cv2.INTER_LANCZOS4)
            crops.append(resized)
        crop_arr = np.stack(crops, axis=0).astype(np.float32) / 255.0
        crop_preview = torch.from_numpy(crop_arr)

        f_pad = _h3_valid_frame_count(n_frames)
        if f_pad > n_frames:
            pad_tail = crop_preview[-1:].repeat(f_pad - n_frames, 1, 1, 1)
            crop_enc_in = torch.cat([crop_preview, pad_tail], dim=0)
        else:
            crop_enc_in = crop_preview

        vid_lat = vae.encode(crop_enc_in)
        if isinstance(vid_lat, NestedTensor):
            vid_lat = vid_lat.unbind()[0]
        t_aud = _timeline._audio_latent_t(f_pad)
        aud_lat = torch.zeros((vid_lat.shape[0], 32, 2, t_aud), dtype=vid_lat.dtype, device=vid_lat.device)
        # Reuse Pass-1 speech audio latent (masked 0) when provided so speaking mouths stay 100% lip-synced
        if isinstance(source_samples, dict) and isinstance(source_samples.get("samples"), NestedTensor):
            src_parts = source_samples["samples"].unbind()
            if len(src_parts) >= 2 and torch.is_tensor(src_parts[1]) and src_parts[1].ndim == 4:
                src_a = src_parts[1].to(device=vid_lat.device, dtype=vid_lat.dtype)
                n_copy = min(int(src_a.shape[-1]), int(t_aud))
                if n_copy > 0:
                    aud_lat[:, :, :, :n_copy] = src_a[:, :, :, :n_copy]
        noise_mask = NestedTensor((torch.ones_like(vid_lat), torch.zeros_like(aud_lat)))

        # Per-frame smoothed confidence weights in [0, 1] so stitcher fades to 0 on turned-away / occluded frames
        # AND fades to 0 on close-up shots where the face is already >= min_face_px!
        raw_w = np.array([
            (
                float(np.clip((c - float(probe_threshold) * 0.75) / max(0.08, float(probe_threshold) * 0.55), 0.0, 1.0))
                * float(np.clip((float(min_face_px) * 1.15 - fpx) / max(24.0, float(min_face_px) * 0.30), 0.0, 1.0))
            )
            if b is not None else 0.0
            for b, c, fpx in zip(raw_boxes, confs, face_px_list)
        ], dtype=np.float64)
        if n_frames >= 5:
            raw_w = np.clip(_smooth_1d_savgol(raw_w, max(5, int(smooth_window)), polyorder=2), 0.0, 1.0)
        frame_weights = [round(float(w), 3) for w in raw_w]

        plan = json.dumps({
            "skip": False,
            "detector": used_det,
            "crop_size": c_size,
            "orig_frames": n_frames,
            "padded_frames": f_pad,
            "orig_hw": [img_h, img_w],
            "median_face_px": round(median_face_px, 1),
            "boxes": boxes,
            "frame_weights": frame_weights,
        })
        logging.info(
            "[MiniMaxH3FaceROICrop] Tracked small face (%s, median=%.0fpx < %dpx) -> %dx%d x %df (%df padded, %dt tokens).",
            used_det, median_face_px, int(min_face_px), c_size, c_size, n_frames, f_pad, int(vid_lat.shape[2]),
        )
        return io.NodeOutput(
            {"samples": NestedTensor((vid_lat, aud_lat)), "noise_mask": noise_mask},
            clean_cond,
            plan,
            crop_preview,
        )


class MiniMaxH3FaceROIStitch(io.ComfyNode):
    """Flow-locked, LAB border-matched elliptical stitch of refined face crops back onto full-resolution video."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3FaceROIStitch",
            display_name="MiniMax H3 Face ROI Stitch (Flow-Lock + LAB Match)",
            category=CATEGORY,
            description=(
                "Composites refined face crops seamlessly back onto full-res video with DIS residual flow lock "
                "(anti-wobble / lip-sync lock), border-ring CIE-LAB tone matching, and cosine elliptical feathering."
            ),
            inputs=[
                io.Image.Input("full_images"),
                io.Image.Input("refined_face_images"),
                io.String.Input("roi_plan"),
                io.Float.Input("feather_ratio", default=0.18, min=0.05, max=0.45, step=0.02),
                io.Combo.Input("color_match", options=["lab_mean_std", "gain_bias", "off"], default="lab_mean_std"),
                io.Boolean.Input("flow_lock", default=True, tooltip="Lock refined features to source head/mouth via smoothed DIS residual flow."),
                io.Float.Input("blend_strength", default=0.90, min=0.0, max=1.0, step=0.05),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE"),
            ],
        )

    @classmethod
    @torch.no_grad()
    def execute(
        cls,
        full_images,
        refined_face_images,
        roi_plan,
        feather_ratio=0.18,
        color_match="lab_mean_std",
        flow_lock=True,
        blend_strength=0.90,
    ):
        if float(blend_strength) <= 1e-4 or not isinstance(roi_plan, str) or not roi_plan.strip().startswith("{"):
            return io.NodeOutput(full_images)
        plan = json.loads(roi_plan)
        if plan.get("skip", True):
            return io.NodeOutput(full_images)

        boxes = plan.get("boxes") or []
        n_frames = min(int(full_images.shape[0]), int(refined_face_images.shape[0]), len(boxes))
        if n_frames <= 0:
            return io.NodeOutput(full_images)
        frame_weights = plan.get("frame_weights")

        out_np = full_images.detach().cpu().float().clamp(0.0, 1.0).numpy().copy()
        ref_np = refined_face_images[:n_frames].detach().cpu().float().clamp(0.0, 1.0).numpy()
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if flow_lock else None
        mask_cache: dict[tuple[int, int], np.ndarray] = {}
        strength = float(np.clip(blend_strength, 0.0, 1.0))

        for i in range(n_frames):
            fw = float(frame_weights[i]) if (isinstance(frame_weights, list) and i < len(frame_weights)) else 1.0
            eff_str = strength * float(np.clip(fw, 0.0, 1.0))
            if eff_str <= 1e-3:
                continue
            x0, y0, x1, y1 = boxes[i]
            bw, bh = int(x1 - x0), int(y1 - y0)
            if bw < 8 or bh < 8:
                continue
            orig_patch = out_np[i, y0:y1, x0:x1]
            ref_patch = cv2.resize(ref_np[i], (bw, bh), interpolation=cv2.INTER_AREA)
            if dis is not None:
                ref_patch = _flow_lock_patch(ref_patch, orig_patch, dis)
            alpha = mask_cache.get((bh, bw))
            if alpha is None:
                alpha = _elliptical_feather_mask(bh, bw, feather_ratio=float(feather_ratio))
                mask_cache[(bh, bw)] = alpha
            ref_matched = _match_patch_color(ref_patch, orig_patch, alpha, mode=str(color_match))
            eff_a = (alpha * eff_str)[..., None]
            out_np[i, y0:y1, x0:x1] = orig_patch * (1.0 - eff_a) + ref_matched * eff_a

        logging.info(
            "[MiniMaxH3FaceROIStitch] Stitched %df refined face ROI (color=%s, flow_lock=%s, strength=%.2f).",
            n_frames, color_match, flow_lock, strength,
        )
        return io.NodeOutput(torch.from_numpy(out_np))
