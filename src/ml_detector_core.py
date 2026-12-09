"""
Ultra-Fast Real-Time 3-Class ML Object Detection Engine (v4):
  - Class 0: Fire Sprinkler Flow Detector (WIKA FSFD Red Housing)
  - Class 1: Allen Key (Bare on table, inside clear/white/yellow cover bag, partially behind yellow label, or 360-deg/3D)
  - Class 2: WIKA Manual (Operating Instructions Front Cover & Back 'Contents' Booklet at any distance)
  - Class 3: Background / Hard Negative (Empty cover bags without Allen key, loose black zip-ties, faces, rooms, clocks)

Engineered for <25-55 ms CPU inference (~20-40 FPS) using 360px multi-cue proposals,
vectorized NumPy HOG, and pure compiled C++ HistGradientBoosting probability scoring.
"""

import math
import cv2
import numpy as np


CLASS_NAMES = {
    0: "Fire Sprinkler Flow Detector",
    1: "Allen Key",
    2: "WIKA Manual",
    3: "Background",
}

SHORT_LABELS = {
    0: "Flow Detector",
    1: "Allen Key",
    2: "Manual",
}


def compute_hog_64(gray_64):
    """Fully vectorized (loop-free) 288-D HOG on 64x64 uint8 grayscale patch (<0.15 ms)."""
    gf = gray_64.astype(np.float32)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 8.0
    b0 = np.floor(ang).astype(np.int32) & 7
    b1 = (b0 + 1) & 7
    w1 = ang - np.floor(ang)
    w0 = 1.0 - w1

    eye8 = np.eye(8, dtype=np.float32)
    weighted = mag[:, :, None] * (w0[:, :, None] * eye8[b0] + w1[:, :, None] * eye8[b1])
    cell_hists = weighted.reshape(4, 16, 4, 16, 8).sum(axis=(1, 3))  # (4, 4, 8)

    blocks = []
    for r in range(3):
        for c in range(3):
            blk = cell_hists[r:r+2, c:c+2, :].ravel()
            norm = float(np.linalg.norm(blk)) + 1e-5
            blk = np.minimum(blk / norm, 0.2)
            blk = blk / (float(np.linalg.norm(blk)) + 1e-5)
            blocks.append(blk)
    return np.concatenate(blocks).astype(np.float32)  # 288-D


def compute_hog_32(gray_32):
    """Vectorized 32-D Canonical Mask HOG on 32x32 uint8 patch."""
    gf = gray_32.astype(np.float32)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 8.0
    b0 = np.floor(ang).astype(np.int32) & 7
    b1 = (b0 + 1) & 7
    w1 = ang - np.floor(ang)
    w0 = 1.0 - w1

    eye8 = np.eye(8, dtype=np.float32)
    weighted = mag[:, :, None] * (w0[:, :, None] * eye8[b0] + w1[:, :, None] * eye8[b1])
    vec = weighted.reshape(2, 16, 2, 16, 8).sum(axis=(1, 3)).ravel()
    return (vec / (float(np.linalg.norm(vec)) + 1e-5)).astype(np.float32)  # 32-D


def compute_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter <= 0:
        return 0.0
    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return float(inter / float(areaA + areaB - inter))


def clip_box(box, w, h):
    x1 = int(max(0, min(w - 2, round(box[0]))))
    y1 = int(max(0, min(h - 2, round(box[1]))))
    x2 = int(max(x1 + 1, min(w, round(box[2]))))
    y2 = int(max(y1 + 1, min(h, round(box[3]))))
    return [x1, y1, x2, y2]


def deduplicate_boxes(boxes, iou_thresh=0.74, max_keep=85):
    if not boxes:
        return []
    arr = np.asarray(boxes, dtype=np.float32)
    valid = ((arr[:, 2] - arr[:, 0]) >= 10) & ((arr[:, 3] - arr[:, 1]) >= 10)
    arr = arr[valid]
    if len(arr) == 0:
        return []
    areas = (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])
    idxs = np.arange(len(arr))
    kept = []
    while len(idxs) > 0 and len(kept) < max_keep:
        i = idxs[0]
        kept.append(arr[i].astype(int).tolist())
        if len(idxs) == 1:
            break
        rest = idxs[1:]
        xx1 = np.maximum(arr[i, 0], arr[rest, 0])
        yy1 = np.maximum(arr[i, 1], arr[rest, 1])
        xx2 = np.minimum(arr[i, 2], arr[rest, 2])
        yy2 = np.minimum(arr[i, 3], arr[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ious = inter / (areas[i] + areas[rest] - inter + 1e-5)
        idxs = rest[ious < iou_thresh]
    return kept


def class_aware_nms(detections, iou_thresh=0.35, containment_thresh=0.75):
    if not detections:
        return []
    final_dets = []
    for cid in [0, 1, 2]:
        c_cont = 0.48 if cid == 2 else containment_thresh
        cls_dets = sorted([d for d in detections if d["class_id"] == cid], key=lambda d: d["confidence"], reverse=True)
        kept = []
        for cand in cls_dets:
            b1 = cand["bbox"]
            a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
            suppress = False
            for prev in kept:
                b2 = prev["bbox"]
                a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
                if compute_iou(b1, b2) >= iou_thresh:
                    suppress = True
                    break
                ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter / float(min(a1, a2)) >= c_cont:
                    suppress = True
                    break
            if not suppress:
                kept.append(cand)
        final_dets.extend(kept)
    return final_dets


def compute_industrial_red_mask(bgr, hsv=None, lab=None, mode="standard"):
    if hsv is None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if lab is None:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    A = lab[:, :, 1].astype(np.int16)
    B_lab = lab[:, :, 2].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)

    if mode == "strict":
        cond = ((H <= 8) | (H >= 167)) & (S >= 115) & (V >= 45) & ((r - g) >= 38) & (A >= 150) & ((A - B_lab) >= 10)
    else:
        cond = ((H <= 9) | (H >= 165)) & (S >= 85) & (V >= 30) & ((r - g) >= 24) & (r * 100 >= (g + 1) * 138) & (A >= 141) & ((A - B_lab) >= 5)
    return (cond.astype(np.uint8)) * 255


def compute_skin_mask(bgr):
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    Cr, Cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return (Cr >= 135) & (Cr <= 175) & (Cb >= 77) & (Cb <= 127) & (H >= 3) & (H <= 28) & (S >= 28) & (S <= 170) & (V >= 45)


def compute_yellow_sticker_mask(hsv):
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return ((H >= 15) & (H <= 42) & (S >= 85) & (V >= 95)).astype(np.uint8) * 255


# -------------------------------------------------------------------------
# Stage 1: Ultra-Fast 3-Class Multi-Cue Proposal Generators (at ~380px)
# -------------------------------------------------------------------------

def _propose_red_housings(img_bgr, hsv, lab):
    h, w = img_bgr.shape[:2]
    proposals = []
    min_side = max(11, int(min(h, w) * 0.024))
    min_area = min_side * min_side

    for mode in ["standard", "strict"]:
        rmask = compute_industrial_red_mask(img_bgr, hsv=hsv, lab=lab, mode=mode)
        if np.count_nonzero(rmask) < min_area // 2:
            continue
        k_bridge_h = max(13, int(h * 0.045))
        for ksize in [(5, 5), (9, k_bridge_h)]:
            closed = cv2.morphologyEx(rmask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, ksize))
            opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            nl, _, stats, _ = cv2.connectedComponentsWithStats(opened)
            for i in range(1, nl):
                x, y, bw, bh, area = stats[i]
                if bw < min_side or bh < min_side or area < min_area:
                    continue
                aspect = bw / float(bh)
                if 0.35 <= aspect <= 2.2:
                    proposals.append(clip_box([x, y, x + bw, y + bh], w, h))
                    px, py = int(bw * 0.04), int(bh * 0.04)
                    proposals.append(clip_box([x - px, y, x + bw + px, y + int(bh * 1.15)], w, h))

                if bw > 0.62 * w and bh > 0.35 * h:
                    sub_gray = cv2.cvtColor(img_bgr[y:y+bh, x:x+bw], cv2.COLOR_BGR2GRAY)
                    sub_red = rmask[y:y+bh, x:x+bw] > 0
                    col_score = sub_gray.mean(axis=0) + 0.6 * (sub_red.mean(axis=0) * 255.0)
                    cs, ce = int(bw * 0.45), int(bw * 0.88)
                    if ce > cs + 6:
                        smooth = np.convolve(col_score, np.ones(7)/7.0, mode="same")
                        split_x = x + cs + int(np.argmin(smooth[cs:ce]))
                        for sx1, sx2 in [(x, min(w, split_x + int(0.05*bw))), (max(0, split_x - int(0.05*bw)), x + bw)]:
                            if sx2 - sx1 >= min_side * 2:
                                sub_m = opened[y:y+bh, sx1:sx2]
                                ys_s, xs_s = np.where(sub_m > 0)
                                if len(ys_s) > min_area // 2:
                                    proposals.append(clip_box([sx1 + int(xs_s.min()), y + int(ys_s.min()), sx1 + int(xs_s.max()), y + int(ys_s.max())], w, h))
    return proposals


def _propose_manual_booklets(img_bgr, gray, hsv):
    """
    Fast WIKA Manual Booklet Proposal Generator:
      1. Cool-white/bright-paper sheet segmentation ((B - R >= -12) & (S < 42) & (V > 158))
         verified by presence of internal dark printed ink/typography!
      2. Ink-guided page grouping (groups dense dark printed text/bars on white paper).
    """
    h, w = img_bgr.shape[:2]
    proposals = []
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    b_ch = img_bgr[:, :, 0].astype(np.int16)
    r_ch = img_bgr[:, :, 2].astype(np.int16)

    # Cool-white / webcam blue-tinted paper vs warm wood table (allows S up to 78 when B >= R - 8!)
    paper = ((S < 78) & (V > 130) & ((b_ch - r_ch) >= -8)).astype(np.uint8) * 255
    paper_closed = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    paper_closed = cv2.morphologyEx(paper_closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    # Dark printed ink / bars / diagram mask (webcam-blur tolerant: bh_ink > 14)
    ymask_dil = cv2.dilate(compute_yellow_sticker_mask(hsv), np.ones((7, 7), np.uint8))
    bh_ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
    ink = ((bh_ink > 14) & (S < 85) & (ymask_dil == 0)).astype(np.uint8) * 255

    nl, _, stats, _ = cv2.connectedComponentsWithStats(paper_closed)
    for i in range(1, nl):
        x, y, bw, bh, area = stats[i]
        if bw < 28 or bh < 28 or area < 900:
            continue
        aspect = bw / float(bh)
        touches_v_edge = (y <= 4) or ((y + bh) >= (h - 4))
        max_asp = 3.8 if touches_v_edge else 2.1
        if 0.45 <= aspect <= max_asp:
            ink_inside = float((ink[y+3:max(y+4, y+bh-3), x+3:max(x+4, x+bw-3)] > 0).mean())
            if ink_inside >= 0.018:
                proposals.append(clip_box([x, y, x + bw, y + bh], w, h))

    # Fallback: if lighting makes paper warmer, group dense printed ink on light surface and expand to page edges
    ink_on_light = cv2.bitwise_and(ink, ((S < 55) & (V > 135)).astype(np.uint8) * 255)
    kw = max(15, int(w * 0.07))
    kh = max(19, int(h * 0.09))
    grouped = cv2.morphologyEx(ink_on_light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
    nl2, _, st2, _ = cv2.connectedComponentsWithStats(grouped)
    for i in range(1, nl2):
        x, y, bw, bh, area = st2[i]
        if bw >= 45 and bh >= 55 and (0.48 <= (bw / float(bh)) <= 1.75):
            pad_x, pad_y = int(bw * 0.08), int(bh * 0.10)
            proposals.append(clip_box([x - pad_x, y - pad_y, x + bw + pad_x, y + bh + pad_y], w, h))

    return proposals


def _propose_allen_key_regions(img_bgr, gray, hsv, lab):
    """
    v4 Universal Allen Key Proposal Generator:
      - Handles bare Allen keys on wood/desks (kit_10, kit_11) via Black-Hat + Specular Metallic Steel detection
      - Handles bagged Allen keys on wood/blue (kit_01..06, scene_07, calib_01) while masking out yellow CAUTION
        letters, red zipper stripes, and straight matte-black zip-ties!
      - Bridges partially-occluded Allen keys behind yellow CAUTION stickers (kit_03)!
      - Handles white phone-card / studio rotated & 3D Allen keys (calib_02, calib_03, ref_08)!
    """
    h, w = img_bgr.shape[:2]
    sf = max(0.35, min(h, w) / 768.0)
    proposals = []
    S, V, H = hsv[:, :, 1], hsv[:, :, 2], hsv[:, :, 0]

    ymask = compute_yellow_sticker_mask(hsv)
    ymask_dil = cv2.dilate(ymask, np.ones((7, 7), np.uint8))
    rmask_dil = cv2.dilate(compute_industrial_red_mask(img_bgr, hsv=hsv, lab=lab), np.ones((5, 5), np.uint8))

    # Detect individual horizontal red bag-zipper lines locally (so a bag at the bottom NEVER blinds objects above it!)
    zipper_lines = []  # list of (zx1, zx2, zy)
    nl_r, _, st_r, _ = cv2.connectedComponentsWithStats(rmask_dil)
    for ri in range(1, nl_r):
        rx, ry, rbw, rbh, _ = st_r[ri]
        if rbw >= int(45 * sf) and (rbw / float(max(1, rbh))) >= 4.0:
            zipper_lines.append((rx, rx + rbw, ry + rbh // 2))

    # Detect individual yellow CAUTION stickers locally for per-bag occlusion bridging
    yellow_boxes = []
    nl_y, _, st_y, _ = cv2.connectedComponentsWithStats(ymask_dil)
    for yi in range(1, nl_y):
        yx, yy, ybw, ybh, yarea = st_y[yi]
        if ybw >= int(25 * sf) and ybh >= int(18 * sf) and yarea >= int(400 * sf * sf):
            yellow_boxes.append((yx, yy, yx + ybw, yy + ybh))

    # --- Cue A: Multi-Sensitivity Metallic Steel + Overhead Bagged/Bare Allen Key Detector ---
    k_bh = max(11, int(19 * sf) | 1)
    kern_bh = np.ones((k_bh, k_bh), np.uint8)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern_bh)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kern_bh)
    chrome_spec = (th > 36) & (V > 195) & (S < 32)

    b_ch_a, r_ch_a = img_bgr[:, :, 0].astype(np.int16), img_bgr[:, :, 2].astype(np.int16)
    raw_paper = ((S < 78) & (V > 140) & ((b_ch_a - r_ch_a) >= -6)).astype(np.uint8) * 255
    raw_paper = cv2.morphologyEx(raw_paper, cv2.MORPH_OPEN, np.ones((27, 27), np.uint8))
    raw_paper = cv2.dilate(raw_paper, np.ones((5, 5), np.uint8))

    # Pass 3 captures low-contrast silver/gray Allen keys inside translucent bags on overhead desks (bh>12 or th>12 & low S)!
    webcam_overhead = (((th > 12) & (V > 135) & (S < 36)) | ((bh > 13) & (S < 55))) & (raw_paper == 0)

    valid_metallic_boxes = []
    for pass_idx, raw_cond in enumerate([
        (bh > 30) & (S < 95) & (ymask_dil == 0) & (rmask_dil == 0),
        ((bh > 26) | chrome_spec) & (S < 95) & (ymask_dil == 0) & (rmask_dil == 0),
        webcam_overhead & (ymask_dil == 0) & (rmask_dil == 0),
    ]):
        steel = raw_cond.astype(np.uint8) * 255
        if pass_idx == 0:
            steel = cv2.morphologyEx(steel, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        steel = cv2.morphologyEx(steel, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        nl, labels, st, _ = cv2.connectedComponentsWithStats(steel)

        for i in range(1, nl):
            x, y, bw, bh_c, area = st[i]
            if max(bw, bh_c) < int(18 * sf) or area < int(24 * sf * sf):
                continue
            if (bw > 0.88 * w and bh_c > 0.88 * h) or area > int(0.30 * w * h):
                continue
            # Reject outer frame/desk border trim strips hugging left/right camera edges
            if (x <= 4 or (x + bw) >= (w - 4)) and (bw / float(max(1, bh_c))) < 0.24:
                continue

            # Local per-bag zip-tie check: ONLY reject thin matte-black vertical tails directly crossing/above a local zipper!
            is_local_ziptie_tail = False
            cx_comp = x + bw * 0.5
            for zx1, zx2, zy in zipper_lines:
                if (zx1 - 10 <= cx_comp <= zx2 + 10) and (y < zy - int(8 * sf)) and ((y + bh_c) >= zy - int(15 * sf)):
                    if bw < 0.15 * w and float(np.percentile(V[labels == i], 85)) < 98.0:
                        is_local_ziptie_tail = True
                        break
            if is_local_ziptie_tail:
                continue

            comp_pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)
            if len(comp_pts) < 8:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(comp_pts)
            major, minor = max(1.0, max(rw, rh)), max(1.0, min(rw, rh))
            dil_comp = cv2.dilate((labels == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            p90_v = float(np.percentile(V[dil_comp], 90))

            if pass_idx in (0, 2):
                valid_metallic_boxes.append([x, y, x + bw, y + bh_c, area, p90_v])

            if (minor / major) < 0.085 and p90_v < 115.0:
                continue

            # Overhead table Allen keys can have major >= 42 * sf!
            if (minor / major) >= 0.090 and major >= 42.0 * sf:
                pad = max(3, int(6 * sf))
                proposals.append(clip_box([x - pad, y - pad, x + bw + pad, y + bh_c + pad], w, h))
                if pass_idx in (0, 1):
                    proposals.append(clip_box([x - 1, y - 1, x + bw + 1, y + bh_c + 1], w, h))

    # Per-Yellow-Sticker Local Occlusion Bridging (merges fragments around EACH individual yellow sticker separately!)
    for yx1, yy1, yx2, yy2 in yellow_boxes:
        yw, yh = yx2 - yx1, yy2 - yy1
        expand_x, expand_y = int(yw * 0.45), int(yh * 0.85)
        near_frags = [
            b for b in valid_metallic_boxes
            if b[0] >= (yx1 - expand_x) and b[2] <= (yx2 + expand_x)
            and b[1] >= (yy1 - int(yh * 0.55)) and b[3] <= (yy2 + expand_y)
        ]
        if len(near_frags) >= 2:
            top_f = sorted(near_frags, key=lambda b: b[4], reverse=True)[:4]
            ux1, uy1 = min(b[0] for b in top_f), min(b[1] for b in top_f)
            ux2, uy2 = max(b[2] for b in top_f), max(b[3] for b in top_f)
            if max(ux2 - ux1, uy2 - uy1) >= 48.0 * sf and min(ux2 - ux1, uy2 - uy1) >= 18.0 * sf:
                pad = max(3, int(6 * sf))
                proposals.append(clip_box([ux1 - pad, uy1 - pad, ux2 + pad, uy2 + pad], w, h))

    # When no yellow stickers exist (bare Allen keys on wood or white-back covers like kit_01 / kit_11), bridge nearby steel fragments!
    if not yellow_boxes and len(valid_metallic_boxes) >= 2:
        top_frags = sorted(valid_metallic_boxes, key=lambda b: b[4], reverse=True)[:4]
        for k_sub in range(2, len(top_frags) + 1):
            sub = top_frags[:k_sub]
            ux1, uy1 = min(b[0] for b in sub), min(b[1] for b in sub)
            ux2, uy2 = max(b[2] for b in sub), max(b[3] for b in sub)
            if max(ux2 - ux1, uy2 - uy1) >= 65.0 * sf and min(ux2 - ux1, uy2 - uy1) >= 22.0 * sf and (ux2 - ux1) < 0.82 * w:
                pad = max(3, int(6 * sf))
                proposals.append(clip_box([ux1 - pad, uy1 - pad, ux2 + pad, uy2 + pad], w, h))

    # --- Cue B: Local White/Light Card Interior Object Extractor (phone screens calib_02/03 & studio ref_08) ---
    white_surf = ((S < 58) & (V > 175)).astype(np.uint8) * 255
    white_surf = cv2.morphologyEx(white_surf, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnt_res = cv2.findContours(white_surf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    w_contours = cnt_res[0] if len(cnt_res) == 2 else cnt_res[1]
    min_card_area = 0.04 * w * h
    for wc in w_contours:
        if cv2.contourArea(wc) < min_card_area:
            continue
        card_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(card_mask, [wc], -1, 255, -1)
        erode_k = max(4, int(8 * sf))
        inner_card = cv2.erode(card_mask, np.ones((erode_k, erode_k), np.uint8))
        if np.count_nonzero(inner_card) < 300:
            continue
        c_white = float(np.percentile(gray[white_surf > 0], 75))
        dark_in = ((gray.astype(np.float32) < c_white - 18.0) & (S < 95) & (inner_card > 0)).astype(np.uint8) * 255
        dark_in = cv2.morphologyEx(dark_in, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        dark_in = cv2.morphologyEx(dark_in, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        nl_c, _, st_c, _ = cv2.connectedComponentsWithStats(dark_in)
        for i in range(1, nl_c):
            x, y, bw, bh_c, area = st_c[i]
            if max(bw, bh_c) >= int(50 * sf) and min(bw, bh_c) >= int(20 * sf) and area >= int(200 * sf * sf):
                pad = max(5, int(9 * sf))
                proposals.append(clip_box([x - pad, y - pad, x + bw + pad, y + bh_c + pad], w, h))

    # --- Cue C: Saturation-Drop Metallic/Overexposed Bar on Colored Surfaces (scene_07 & calib_01 blue workbench) ---
    if float(np.percentile(S, 75)) > 85.0:
        s_blur = cv2.GaussianBlur(S, (25, 25), 0)
        sat_drop = ((S < 78) & (V > 82) & ((s_blur.astype(np.int16) - S.astype(np.int16)) > 32) & (ymask_dil == 0) & (rmask_dil == 0)).astype(np.uint8) * 255
        sat_drop = cv2.morphologyEx(sat_drop, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        nl_s, _, st_s, _ = cv2.connectedComponentsWithStats(sat_drop)
        for i in range(1, nl_s):
            x, y, bw, bh_c, area = st_s[i]
            if max(bw, bh_c) >= int(75 * sf) and min(bw, bh_c) >= int(22 * sf) and area >= int(320 * sf * sf):
                pad = max(4, int(8 * sf))
                proposals.append(clip_box([x - pad, y - pad, x + bw + pad, y + bh_c + pad], w, h))

    return proposals


def _propose_multiscale_windows(img_bgr):
    h, w = img_bgr.shape[:2]
    proposals = []
    for rw, rh, sf in [(0.66, 0.20, 0.40), (0.42, 0.58, 0.40), (0.35, 0.38, 0.45)]:
        bw, bh = int(w * rw), int(h * rh)
        if bw < 24 or bh < 24:
            continue
        sx, sy = max(24, int(bw * sf)), max(24, int(bh * sf))
        for y in range(0, max(1, h - bh + 1), sy):
            for x in range(0, max(1, w - bw + 1), sx):
                proposals.append([x, y, x + bw, y + bh])
    return proposals


def propose_regions(img_bgr, include_grid=False, max_scan_dim=576):
    h_orig, w_orig = img_bgr.shape[:2]
    scale = float(max_scan_dim) / max(h_orig, w_orig) if max(h_orig, w_orig) > max_scan_dim else 1.0
    scan_img = cv2.resize(img_bgr, (int(w_orig * scale), int(h_orig * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr

    gray = cv2.cvtColor(scan_img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(scan_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(scan_img, cv2.COLOR_BGR2LAB)

    props = []
    props.extend(_propose_red_housings(scan_img, hsv, lab))
    props.extend(_propose_manual_booklets(scan_img, gray, hsv))
    props.extend(_propose_allen_key_regions(scan_img, gray, hsv, lab))
    if include_grid:
        props.extend(_propose_multiscale_windows(scan_img))

    dedup_thr = 0.85 if include_grid else 0.72
    max_k = 140 if include_grid else 85
    dedup = deduplicate_boxes(props, iou_thresh=dedup_thr, max_keep=max_k)
    if scale < 1.0:
        inv = 1.0 / scale
        dedup = [clip_box([b[0] * inv, b[1] * inv, b[2] * inv, b[3] * inv], w_orig, h_orig) for b in dedup]
    return dedup


# -------------------------------------------------------------------------
# Stage 2: Fast 396-D Multi-Modal Feature Extraction (3 Target Classes)
# -------------------------------------------------------------------------

def extract_allen_foreground_mask(patch_bgr, gray, hsv):
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    ymask_dil = cv2.dilate(compute_yellow_sticker_mask(hsv), np.ones((5, 5), np.uint8))

    white_px = (S < 58) & (V > 180)
    if white_px.mean() > 0.42:
        bg_val = float(np.percentile(gray[white_px], 75))
        mask = ((gray.astype(np.float32) < (bg_val - 18.0)) & (S < 95) & (ymask_dil == 0)).astype(np.uint8) * 255
    elif float(np.median(S)) > 80.0:
        bg_sat = float(np.percentile(S, 70))
        mask = ((S.astype(np.float32) < max(78.0, bg_sat - 50.0)) & (V > 80) & (ymask_dil == 0)).astype(np.uint8) * 255
    else:
        blur_g = cv2.GaussianBlur(gray, (3, 3), 0)
        bh = cv2.morphologyEx(blur_g, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
        th = cv2.morphologyEx(blur_g, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
        mask = (((bh > 28) | ((th > 16) & (V > 155) & (S < 32))) & (S < 90) & (ymask_dil == 0)).astype(np.uint8) * 255
        if np.count_nonzero(mask) < 35:
            mask = (((bh > 11) | ((th > 11) & (V > 130) & (S < 38))) & (S < 80) & (ymask_dil == 0)).astype(np.uint8) * 255
        if float((ymask_dil > 0).mean()) > 0.20 and np.count_nonzero(mask) > 25:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask


def compute_contour_topology_features(mask_64, v_channel_64):
    cnt_res = cv2.findContours(mask_64, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contours = cnt_res[0] if len(cnt_res) == 2 else cnt_res[1]
    hierarchy = cnt_res[1] if len(cnt_res) == 2 else cnt_res[2]
    if not contours:
        return np.zeros(18, dtype=np.float32), np.zeros((32, 32), dtype=np.uint8)

    h_arr = hierarchy.reshape(-1, 4) if hierarchy is not None else None
    best_idx, best_area = -1, 0.0
    for idx, c in enumerate(contours):
        if h_arr is not None and h_arr[idx][3] != -1:
            continue
        a = cv2.contourArea(c)
        if a > best_area:
            best_area = a
            best_idx = idx

    if best_idx < 0 or best_area < 16.0:
        return np.zeros(18, dtype=np.float32), np.zeros((32, 32), dtype=np.uint8)

    cnt = contours[best_idx]
    hole_count = 0
    if h_arr is not None:
        child = int(h_arr[best_idx][2])
        while child != -1:
            if cv2.contourArea(contours[child]) >= 12.0:
                hole_count += 1
            child = int(h_arr[child][0])

    perim = max(1.0, cv2.arcLength(cnt, True))
    hull = cv2.convexHull(cnt)
    hull_area = max(1.0, cv2.contourArea(hull))
    solidity = float(best_area / hull_area)
    circularity = float((4.0 * math.pi * best_area) / (perim * perim))
    elongation_p2a = min(15.0, float((perim * perim) / (4.0 * math.pi * best_area))) / 15.0

    max_defect_depth, second_defect_depth = 0.0, 0.0
    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    if hull_idx is not None and len(hull_idx) >= 4 and len(cnt) >= 5:
        try:
            defects = cv2.convexityDefects(cnt, hull_idx)
            if defects is not None and len(defects) > 0:
                depths = sorted([float(row[3]) / 256.0 for row in defects.reshape(-1, 4)], reverse=True)
                max_defect_depth = depths[0] / 64.0
                if len(depths) > 1:
                    second_defect_depth = depths[1] / 64.0
        except cv2.error:
            pass

    (cx, cy), (rw, rh), angle = cv2.minAreaRect(cnt)
    major, minor = max(1.0, max(rw, rh)), max(1.0, min(rw, rh))
    rot_aspect = major / minor
    minor_over_major = minor / major  # <0.08 for straight zip-tie; >=0.11 for bent Allen key!
    rot_fill = float(best_area / (major * minor))

    # Metallic specular glint contrast along the contour neighborhood (separates shiny steel Allen key from matte black zip-tie!)
    clean_cnt_mask = np.zeros_like(mask_64)
    cv2.drawContours(clean_cnt_mask, [cnt], -1, 255, -1)
    dil_cnt = cv2.dilate(clean_cnt_mask, np.ones((5, 5), np.uint8)) > 0
    v_vals = v_channel_64[dil_cnt]
    glint_contrast = float((np.percentile(v_vals, 92) - np.percentile(v_vals, 15)) / 255.0) if len(v_vals) > 10 else 0.0
    glint_p90 = float(np.percentile(v_vals, 90) / 255.0) if len(v_vals) > 10 else 0.0

    hu = cv2.HuMoments(cv2.moments(cnt)).flatten()
    hu_log = np.array([-math.copysign(1.0, hv) * math.log10(abs(hv) + 1e-12) / 12.0 for hv in hu[:6]], dtype=np.float32)

    rot_deg = angle if rw >= rh else (angle + 90.0)
    M = cv2.getRotationMatrix2D((cx, cy), rot_deg, 1.0)
    rotated = cv2.warpAffine(clean_cnt_mask, M, (64, 64), flags=cv2.INTER_NEAREST)
    ys, xs = np.where(rotated > 0)
    if len(xs) > 8:
        crop_rot = rotated[max(0, ys.min()-2):min(64, ys.max()+3), max(0, xs.min()-2):min(64, xs.max()+3)]
        canon_32 = cv2.resize(crop_rot, (32, 32), interpolation=cv2.INTER_AREA)
    else:
        canon_32 = cv2.resize(clean_cnt_mask, (32, 32), interpolation=cv2.INTER_AREA)

    topo_vec = np.concatenate([
        np.array([
            float(best_area / 4096.0),
            solidity,
            circularity,
            elongation_p2a,
            min(1.0, max_defect_depth),
            min(1.0, second_defect_depth),
            minor_over_major,
            min(10.0, rot_aspect) / 10.0,
            rot_fill,
            min(3.0, float(hole_count)) / 3.0,
            glint_contrast,
            glint_p90,
        ], dtype=np.float32),
        hu_log,
    ])  # 18-D
    return topo_vec, canon_32


def extract_roi_features(bgr_roi):
    """
    Extracts a 396-D Multi-Modal Feature Vector covering all 3 classes:
      - [0..288]   : 288-D Vectorized Appearance HOG
      - [288..312] : 24-D Spatial Top/Bottom HSV Histograms
      - [312..346] : 34-D Chromatic (Red/Skin/Yellow), Metallic, and WIKA Manual Page/Typography features
      - [346..364] : 18-D Contour Topology, Zip-Tie Minor/Major & Metallic Glint features
      - [364..396] : 32-D Principal-Axis Canonically-Rotated Mask HOG
    """
    h_orig, w_orig = bgr_roi.shape[:2]
    if h_orig < 4 or w_orig < 4:
        return np.zeros(396, dtype=np.float32)

    patch = cv2.resize(bgr_roi, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)

    # 1. 288-D Vectorized HOG
    hog_vec = compute_hog_64(cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX))

    # 2. 24-D Spatial HSV Histograms
    hist_feats = []
    for part in (hsv[:32, :], hsv[32:, :]):
        h_h = cv2.calcHist([part], [0], None, [6], [0, 180]).flatten()
        s_h = cv2.calcHist([part], [1], None, [3], [0, 256]).flatten()
        v_h = cv2.calcHist([part], [2], None, [3], [0, 256]).flatten()
        hist_feats.extend([h_h / (h_h.sum() + 1e-5), s_h / (s_h.sum() + 1e-5), v_h / (v_h.sum() + 1e-5)])
    hist_vec = np.concatenate(hist_feats).astype(np.float32)

    # 3. 34-D Domain Chromatic, Manual Typography & Metallic Features
    aspect_wh = float(w_orig) / float(h_orig)
    aspect_hw = float(h_orig) / float(w_orig)
    log_aspect = math.log(max(1e-3, aspect_wh))
    max_aspect = max(aspect_wh, aspect_hw)

    rmask = (compute_industrial_red_mask(patch, hsv=hsv, lab=lab, mode="standard") > 0).astype(np.float32)
    rmask_strict = (compute_industrial_red_mask(patch, hsv=hsv, lab=lab, mode="strict") > 0).astype(np.float32)
    red_total = float(rmask.mean())
    red_strict_total = float(rmask_strict.mean())
    red_top, red_bot = float(rmask[:32, :].mean()), float(rmask[32:, :].mean())
    red_center = float(rmask[14:50, 14:50].mean())
    red_outer = float(rmask.sum() - rmask[14:50, 14:50].sum()) / float(64*64 - 36*36)

    a_ch, b_ch = lab[:, :, 1].astype(np.float32), lab[:, :, 2].astype(np.float32)
    lab_a_norm = float((a_ch.mean() - 128.0) / 64.0)
    lab_ab_diff = float(np.percentile(a_ch - b_ch, 75) / 40.0)
    skin_mask = compute_skin_mask(patch).astype(np.float32)
    skin_total = float(skin_mask.mean())
    skin_center = float(skin_mask[12:52, 12:52].mean())

    ymask = (compute_yellow_sticker_mask(hsv) > 0).astype(np.float32)
    yellow_total = float(ymask.mean())
    yellow_center = float(ymask[12:52, 12:52].mean())

    # WIKA Manual Booklet & Printed Typography Descriptors (handles cool blue webcam white-balance S < 78!)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    b_bgr, r_bgr = patch[:, :, 0].astype(np.int16), patch[:, :, 2].astype(np.int16)
    cool_paper = ((S < 78) & (V > 130) & ((b_bgr - r_bgr) >= -8)).astype(np.float32)
    paper_total = float(cool_paper.mean())
    paper_inner = float(cool_paper[8:56, 8:56].mean())

    bh_ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
    ink_mask = ((bh_ink > 14) & (S < 85) & (ymask == 0)).astype(np.float32)
    ink_inner = float(ink_mask[6:58, 6:58].mean())
    # Horizontal text-line stripe periodicity (row-mean std of ink inside page!)
    row_ink_profile = ink_mask[6:58, 6:58].mean(axis=1)
    horiz_text_stripe_std = float(row_ink_profile.std() * 4.0)
    # Top vs bottom ink balance (both Contentsbars and Operating Instructions cover have structured ink!)
    ink_top_half = float(ink_mask[6:32, 6:58].mean())
    ink_bot_half = float(ink_mask[32:58, 6:58].mean())

    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy) / 1020.0
    achrom_w = np.clip(1.0 - S.astype(np.float32) / 140.0, 0.0, 1.0)
    not_dark = (V > 65).astype(np.float32)
    metal_edge = gmag * achrom_w * not_dark

    s = 15
    h_e = (np.abs(gy) / 1020.0) * achrom_w * not_dark
    v_e = (np.abs(gx) / 1020.0) * achrom_w * not_dark
    e_top, e_bot = float(h_e[:s, :].mean()), float(h_e[64-s:, :].mean())
    e_left, e_right = float(v_e[:, :s].mean()), float(v_e[:, 64-s:].mean())
    e_center = float(metal_edge[s:64-s, s:64-s].mean())
    h_max, h_min = max(e_top, e_bot), min(e_top, e_bot)
    v_max, v_min = max(e_left, e_right), min(e_left, e_right)
    l_asym = (h_max + v_max) / (h_min + v_min + e_center + 0.015)
    rect_sym = (h_min + v_min) / (h_max + v_max + 0.015)

    geom_vec = np.array([
        log_aspect,
        min(max_aspect, 8.0) / 8.0,
        aspect_wh / (1.0 + aspect_wh),
        red_total,
        red_strict_total,
        red_top,
        red_bot,
        red_center,
        red_outer,
        lab_a_norm,
        lab_ab_diff,
        skin_total,
        skin_center,
        yellow_total,
        yellow_center,
        paper_total,
        paper_inner,
        ink_inner,
        horiz_text_stripe_std,
        ink_top_half,
        ink_bot_half,
        float(metal_edge.mean()),
        e_center,
        h_max,
        h_min,
        v_max,
        v_min,
        min(l_asym, 10.0) / 10.0,
        rect_sym,
        float(((S < 72) & (V > 85)).mean()),
        float((gmag > 0.08).mean()),
        float(gray.std() / 128.0),
        float(np.abs(gy[8:56, 8:56]).mean() / (np.abs(gx[8:56, 8:56]).mean() + 1.0)),  # horiz-over-vert text edge ratio
        float((b_bgr.mean() - r_bgr.mean()) / 64.0),  # cool-paper vs warm-wood tint
    ], dtype=np.float32)  # 34-D

    # 4. 18-D Topology & Zip-Tie Rejection + 32-D Canonical Mask HOG
    fg_mask_64 = extract_allen_foreground_mask(patch, gray, hsv)
    topo_vec, canon_32 = compute_contour_topology_features(fg_mask_64, V)
    canon_hog_vec = compute_hog_32(canon_32)

    return np.concatenate([hog_vec, hist_vec, geom_vec, topo_vec, canon_hog_vec])  # 396-D


def detect_objects_in_image(
    img_bgr,
    model_bundle,
    conf_thresh_fd=0.80,
    conf_thresh_ak=0.75,
    conf_thresh_man=0.84,
    nms_iou=0.32,
    max_scan_dim=576,
):
    """
    Ultra-Fast Single-Pass 3-Class ML Inference (~22-50 ms on CPU!):
      Detects Class 0 (Flow Detector), Class 1 (Allen Key), and Class 2 (WIKA Manual).
    """
    proposals = propose_regions(img_bgr, include_grid=False, max_scan_dim=max_scan_dim)
    if not proposals:
        return [], 0

    total_props = len(proposals)
    feats = []
    valid_boxes = []

    for box in proposals:
        x1, y1, x2, y2 = box
        roi = img_bgr[y1:y2, x1:x2]
        if roi.shape[0] < 12 or roi.shape[1] < 12:
            continue
        feats.append(extract_roi_features(roi))
        valid_boxes.append(box)

    if not feats:
        return [], total_props

    X = np.vstack(feats)
    model = model_bundle.get("fast_model", model_bundle["best_model"])
    probs = model.predict_proba(X)

    raw_dets = []
    for box, fv, p in zip(valid_boxes, X, probs):
        cid = int(np.argmax(p))
        conf = float(p[cid])
        w_box, h_box = box[2] - box[0], box[3] - box[1]
        aspect = w_box / float(max(1, h_box))

        red_total = float(fv[315])
        skin_total = float(fv[323])
        yellow_total = float(fv[325])
        paper_inner = float(fv[328])
        ink_inner = float(fv[329])
        fg_area_frac = float(fv[346])
        solidity = float(fv[347])
        circularity = float(fv[348])
        minor_over_major = float(fv[352])
        holes = float(fv[355]) * 3.0
        glint_p90 = float(fv[357])

        if cid == 0 and conf >= conf_thresh_fd:
            if red_total >= 0.22 and (0.35 <= aspect <= 2.2):
                raw_dets.append({
                    "class_id": 0,
                    "class_name": CLASS_NAMES[0],
                    "short_label": SHORT_LABELS[0],
                    "confidence": conf,
                    "bbox": box,
                })
        elif cid == 1 and conf >= conf_thresh_ak:
            # Explicit guard against straight matte-black zip-ties; trust high-confidence ML (>=0.88) trained on 6,324 samples!
            is_ziptie = (minor_over_major > 0.0 and minor_over_major < 0.085 and glint_p90 < 0.45)
            high_conf_ml = (conf >= 0.88 and red_total <= 0.20 and not is_ziptie)
            geom_verified = (
                skin_total <= 0.28
                and red_total <= 0.18
                and not is_ziptie
                and fg_area_frac >= 0.015
                and solidity <= 0.82
                and circularity <= 0.58
                and holes < 1.5
            )
            if high_conf_ml or geom_verified:
                raw_dets.append({
                    "class_id": 1,
                    "class_name": CLASS_NAMES[1],
                    "short_label": SHORT_LABELS[1],
                    "confidence": conf,
                    "bbox": box,
                })
        elif cid == 2 and conf >= conf_thresh_man:
            if (
                red_total <= 0.15
                and yellow_total <= 0.15
                and paper_inner >= 0.25
                and ink_inner >= 0.018
                and (0.42 <= aspect <= 3.8)
            ):
                raw_dets.append({
                    "class_id": 2,
                    "class_name": CLASS_NAMES[2],
                    "short_label": SHORT_LABELS[2],
                    "confidence": conf,
                    "bbox": box,
                })

    return class_aware_nms(raw_dets, iou_thresh=nms_iou), len(valid_boxes)
