"""
Ultra-Fast Real-Time 5-Class ML Object Detection Engine (v5):
  - Class 0: Fire Sprinkler Flow Detector (WIKA FSFD Red Housing)
  - Class 1: Allen Key (With Cover)  — Allen key inside clear ziplock pouch (yellow CAUTION side OR white back side up)
  - Class 2: Allen Key (Without Cover) — Bare metallic L-shaped Allen key on desk/surface without cover bag
  - Class 3: Only Cover — Empty ziplock cover pouch (yellow CAUTION side OR white back side up) WITHOUT Allen key
  - Class 4: WIKA Manual — Operating Instructions Front Cover & Back 'Contents' Booklet at any orientation/lighting
  - Class 5: Background / Hard Negative — Loose black zip-ties, protruding zip-tie tails, desk/cubicle edges, wall sheets, faces, clocks

Engineered for fast single-pass CPU inference using multi-cue 576px proposals,
vectorized NumPy HOG, canonical pouch-content ridge inspection, and compiled C++ HistGradientBoosting.
"""

import math
import cv2
import numpy as np


CLASS_NAMES = {
    0: "Fire Sprinkler Flow Detector",
    1: "Allen Key (With Cover)",
    2: "Allen Key (Without Cover)",
    3: "Only Cover",
    4: "WIKA Manual",
    5: "Background",
}

SHORT_LABELS = {
    0: "Flow Detector",
    1: "Allen Key (With Cover)",
    2: "Allen Key (Without Cover)",
    3: "Only Cover",
    4: "Manual",
}

TARGET_CLASS_IDS = [0, 1, 2, 3, 4]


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


def compute_intersection_area(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    return max(0, xB - xA) * max(0, yB - yA)


def clip_box(box, w, h):
    x1 = int(max(0, min(w - 2, round(box[0]))))
    y1 = int(max(0, min(h - 2, round(box[1]))))
    x2 = int(max(x1 + 1, min(w, round(box[2]))))
    y2 = int(max(y1 + 1, min(h, round(box[3]))))
    return [x1, y1, x2, y2]


def deduplicate_boxes(boxes, iou_thresh=0.76, max_keep=105):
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


def class_aware_nms(detections, iou_thresh=0.35, containment_thresh=0.68):
    """
    v5 5-Class & Cross-State Non-Maximum Suppression:
      1. Within each class (0..4), deduplicates overlapping/nested boxes.
      2. Mutually exclusive pouch states (Class 1 'Allen Key (With Cover)' vs Class 3 'Only Cover'):
         only one state can win on the same physical pouch!
      3. Suppresses 'Allen Key (Without Cover)' (Class 2) if physically enclosed inside a detected
         'Allen Key (With Cover)' or 'Only Cover' pouch!
    """
    if not detections:
        return []

    per_class_kept = []
    for cid in TARGET_CLASS_IDS:
        c_cont = 0.48 if cid in (1, 3, 4) else containment_thresh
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
                inter = compute_intersection_area(b1, b2)
                if inter / float(min(a1, a2)) >= c_cont:
                    suppress = True
                    break
            if not suppress:
                kept.append(cand)
        per_class_kept.extend(kept)

    # Cross-class resolution between pouch classes (1 vs 3) and pouch-vs-manual (1/3 vs 4)
    pouch_and_other = sorted(per_class_kept, key=lambda d: d["confidence"], reverse=True)
    resolved = []
    for cand in pouch_and_other:
        b1 = cand["bbox"]
        a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        cid1 = cand["class_id"]
        conflict = False
        for prev in resolved:
            cid2 = prev["class_id"]
            if cid1 == cid2:
                continue
            b2 = prev["bbox"]
            a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
            iou = compute_iou(b1, b2)
            inter = compute_intersection_area(b1, b2)
            min_cont = inter / float(min(a1, a2))
            # Mutually exclusive pouch states (With Cover vs Only Cover)
            if {cid1, cid2} == {1, 3} and (iou >= 0.28 or min_cont >= 0.50):
                conflict = True
                break
            # Manual vs White-back Cover overlap
            if cid1 in (1, 3, 4) and cid2 in (1, 3, 4) and iou >= 0.48:
                conflict = True
                break
        if not conflict:
            resolved.append(cand)

    # Finally, any Class 2 ('Allen Key (Without Cover)') enclosed inside a detected pouch (Class 1 or 3) is part of that pouch!
    pouches = [d for d in resolved if d["class_id"] in (1, 3)]
    final_dets = []
    for d in resolved:
        if d["class_id"] == 2 and pouches:
            b = d["bbox"]
            ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            inside_pouch = False
            for p in pouches:
                pb = p["bbox"]
                inter = compute_intersection_area(b, pb)
                if (pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[3]) or (inter / float(ab) >= 0.38):
                    inside_pouch = True
                    break
            if inside_pouch:
                continue
        final_dets.append(d)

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


def compute_yellow_sticker_mask(hsv, bgr=None, soft=False):
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if soft and bgr is not None:
        b = bgr[:, :, 0].astype(np.int16)
        g = bgr[:, :, 1].astype(np.int16)
        r = bgr[:, :, 2].astype(np.int16)
        cond = (H >= 14) & (H <= 44) & (S >= 44) & (V >= 102) & ((r - b) >= 24) & ((g - b) >= 16)
        return cond.astype(np.uint8) * 255
    return ((H >= 15) & (H <= 42) & (S >= 72) & (V >= 95)).astype(np.uint8) * 255


def compute_thin_red_zipper_mask(img_bgr, hsv):
    """Extracts thin red heat-seal ziplock lines while excluding solid red Flow Detector housings."""
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)
    raw_red = (((H <= 14) | (H >= 164)) & (S >= 32) & (V >= 42) & ((r - g) >= 10)).astype(np.uint8) * 255
    thick_red = cv2.morphologyEx(raw_red, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    thick_red = cv2.dilate(thick_red, np.ones((5, 5), np.uint8))
    return cv2.bitwise_and(raw_red, cv2.bitwise_not(thick_red))


# -------------------------------------------------------------------------
# Stage 1: Ultra-Fast 5-Class Multi-Cue Proposal Generators (at ~576px)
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


def _propose_cover_pouches(img_bgr, gray, hsv):
    """
    v5 Universal Cover Pouch Proposer (for BOTH 'Allen Key (With Cover)' AND 'Only Cover'):
      - Cue P1: Bridged thin red ziplock lines (merges across black zip-ties!) -> projects exact square pouch body.
      - Cue P2: Yellow CAUTION sticker rectangles (standard, overexposed phone glare, or double-bagged assembly) -> expands to pouch bounds.
      - Cue P3: Smooth cool-white sticker-back rectangles (flipped upside-down covers!) -> expands to pouch bounds.
    """
    h, w = img_bgr.shape[:2]
    sf = max(0.35, min(h, w) / 768.0)
    proposals = []
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    b_ch = img_bgr[:, :, 0].astype(np.int16)
    r_ch = img_bgr[:, :, 2].astype(np.int16)

    ymask_soft = compute_yellow_sticker_mask(hsv, bgr=img_bgr, soft=True)
    ymask_clean = cv2.morphologyEx(ymask_soft, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    ymask_clean = cv2.morphologyEx(ymask_clean, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))

    cool_white = ((S < 50) & (V > 126) & (((b_ch - r_ch) >= 2) | (V > 176))).astype(np.uint8) * 255
    cool_white = cv2.morphologyEx(cool_white, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cool_white = cv2.morphologyEx(cool_white, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))

    sticker_union = np.maximum(ymask_clean, cool_white)

    # Cue P1: Thin Red Ziplock Lines (bridged across black zip-ties!)
    thin_red = compute_thin_red_zipper_mask(img_bgr, hsv)
    kw_bridge = max(15, int(27 * sf))
    kh_bridge = max(5, int(9 * sf))

    # Horizontal ziplock lines (upright or upside-down pouches)
    horiz_zip = cv2.morphologyEx(thin_red, cv2.MORPH_CLOSE, np.ones((kh_bridge, kw_bridge), np.uint8))
    nl_hz, _, st_hz, _ = cv2.connectedComponentsWithStats(horiz_zip)
    for i in range(1, nl_hz):
        zx, zy, zbw, zbh, _ = st_hz[i]
        if zbw < int(55 * sf) or (zbw / float(max(1, zbh))) < 3.2 or zbw > int(0.88 * w):
            continue
        pad = max(4, int(0.025 * zbw))
        # Check sticker density below vs above zipper line
        by1_dn, by2_dn = max(0, zy - pad), min(h, int(zy + 1.04 * zbw))
        by1_up, by2_up = max(0, int(zy + zbh - 1.04 * zbw)), min(h, zy + zbh + pad)
        px1, px2 = max(0, zx - pad), min(w, zx + zbw + pad)

        dn_fill = float((sticker_union[by1_dn:by2_dn, px1:px2] > 0).mean()) if by2_dn > by1_dn + 12 else 0.0
        up_fill = float((sticker_union[by1_up:by2_up, px1:px2] > 0).mean()) if by2_up > by1_up + 12 else 0.0

        if dn_fill >= 0.06:
            proposals.append(clip_box([px1, by1_dn, px2, by2_dn], w, h))
            proposals.append(clip_box([px1, by1_dn, px2, min(h, int(zy + 0.96 * zbw))], w, h))
        if up_fill >= 0.09 and dn_fill < 0.14:
            proposals.append(clip_box([px1, by1_up, px2, by2_up], w, h))

    # Vertical ziplock lines (90-degree rotated pouches)
    vert_zip = cv2.morphologyEx(thin_red, cv2.MORPH_CLOSE, np.ones((kw_bridge, kh_bridge), np.uint8))
    nl_vz, _, st_vz, _ = cv2.connectedComponentsWithStats(vert_zip)
    for i in range(1, nl_vz):
        zx, zy, zbw, zbh, _ = st_vz[i]
        if zbh < int(55 * sf) or (zbh / float(max(1, zbw))) < 3.2 or zbh > int(0.88 * h):
            continue
        pad = max(4, int(0.025 * zbh))
        py1, py2 = max(0, zy - pad), min(h, zy + zbh + pad)
        bx1_rt, bx2_rt = max(0, zx - pad), min(w, int(zx + 1.04 * zbh))
        bx1_lt, bx2_lt = max(0, int(zx + zbw - 1.04 * zbh)), min(w, zx + zbw + pad)
        rt_fill = float((sticker_union[py1:py2, bx1_rt:bx2_rt] > 0).mean()) if bx2_rt > bx1_rt + 12 else 0.0
        lt_fill = float((sticker_union[py1:py2, bx1_lt:bx2_lt] > 0).mean()) if bx2_lt > bx1_lt + 12 else 0.0
        if rt_fill >= 0.08 and rt_fill >= lt_fill:
            proposals.append(clip_box([bx1_rt, py1, bx2_rt, py2], w, h))
        elif lt_fill >= 0.08:
            proposals.append(clip_box([bx1_lt, py1, bx2_lt, py2], w, h))

    # Cue P2: Yellow CAUTION Sticker Expansion (works even when red zipper is glared out or double-bagged!)
    nl_y, _, st_y, _ = cv2.connectedComponentsWithStats(ymask_clean)
    for i in range(1, nl_y):
        yx, yy, ybw, ybh, yarea = st_y[i]
        if ybw < int(28 * sf) or ybh < int(18 * sf) or yarea < int(360 * sf * sf):
            continue
        asp = ybw / float(max(1, ybh))
        if not (0.45 <= asp <= 3.2):
            continue
        ex = int(ybw * 0.25)
        ey_top = int(ybh * 0.54)
        ey_bot = int(ybh * 0.64)
        proposals.append(clip_box([yx - ex, yy - ey_top, yx + ybw + ex, yy + ybh + ey_bot], w, h))
        # Extended lower pouch expansion when sticker sits high or top is clipped (audit_01, scene_07, calib_01)
        proposals.append(clip_box([yx - int(ybw * 0.28), yy - int(ybh * 0.35), yx + ybw + int(ybw * 0.28), yy + ybh + int(ybh * 0.96)], w, h))

    # Cue P3: Smooth Cool-White Sticker-Back Card Expansion
    bh_ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
    ink = (bh_ink > 16) & (S < 80)
    nl_w, _, st_w, _ = cv2.connectedComponentsWithStats(cool_white)
    img_area = float(w * h)
    for i in range(1, nl_w):
        cx, cy, cbw, cbh, carea = st_w[i]
        if cbw < int(32 * sf) or cbh < int(20 * sf):
            continue
        if carea < 0.004 * img_area or carea > 0.20 * img_area:
            continue
        # Exclude architectural walls/boards touching outer image edges
        if cx <= 3 or cy <= 3 or (cx + cbw) >= (w - 3) or (cy + cbh) >= (h - 3):
            continue
        rect_fill = carea / float(max(1, cbw * cbh))
        asp = cbw / float(max(1, cbh))
        if rect_fill < 0.65 or not (0.45 <= asp <= 2.6):
            continue
        # Smooth white pouch cards have almost no printed text lines (unlike Manual booklets!)
        ink_frac = float(ink[cy+3:max(cy+4, cy+cbh-3), cx+3:max(cx+4, cx+cbw-3)].mean())
        if ink_frac <= 0.045:
            ex = int(cbw * 0.25)
            ey_top = int(cbh * 0.56)
            ey_bot = int(cbh * 0.62)
            proposals.append(clip_box([cx - ex, cy - ey_top, cx + cbw + ex, cy + cbh + ey_bot], w, h))

    return proposals


def _propose_manual_booklets(img_bgr, gray, hsv):
    h, w = img_bgr.shape[:2]
    proposals = []
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    b_ch = img_bgr[:, :, 0].astype(np.int16)
    r_ch = img_bgr[:, :, 2].astype(np.int16)

    ymask_dil = cv2.dilate(compute_yellow_sticker_mask(hsv, bgr=img_bgr, soft=True), np.ones((7, 7), np.uint8))
    bh_ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
    ink = ((bh_ink > 14) & (S < 85) & (ymask_dil == 0)).astype(np.uint8) * 255

    for paper_cond in [
        (S < 40) & (V > 165) & ((b_ch - r_ch) >= -14),
        (S < 44) & (V > 158) & ((b_ch - r_ch) >= -12),
        (S < 78) & (V > 130) & ((b_ch - r_ch) >= 4),
    ]:
        paper = (paper_cond.astype(np.uint8)) * 255
        paper_closed = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        paper_closed = cv2.morphologyEx(paper_closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        nl, _, stats, _ = cv2.connectedComponentsWithStats(paper_closed)
        for i in range(1, nl):
            x, y, bw, bh, area = stats[i]
            if bw < 28 or bh < 28 or area < 900 or area > int(0.82 * w * h):
                continue
            aspect = bw / float(bh)
            touches_v_edge = (y <= 4) or ((y + bh) >= (h - 4))
            max_asp = 3.8 if touches_v_edge else 2.2
            if 0.45 <= aspect <= max_asp:
                ink_inside = float((ink[y+3:max(y+4, y+bh-3), x+3:max(x+4, x+bw-3)] > 0).mean())
                if ink_inside >= 0.015:
                    proposals.append(clip_box([x, y, x + bw, y + bh], w, h))

    ink_on_light = cv2.bitwise_and(ink, ((S < 55) & (V > 135)).astype(np.uint8) * 255)
    kw = max(15, int(w * 0.07))
    kh = max(19, int(h * 0.09))
    grouped = cv2.morphologyEx(ink_on_light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
    nl2, _, st2, _ = cv2.connectedComponentsWithStats(grouped)
    for i in range(1, nl2):
        x, y, bw, bh, _ = st2[i]
        if bw >= 45 and bh >= 55 and (0.48 <= (bw / float(bh)) <= 1.75):
            pad_x, pad_y = int(bw * 0.08), int(bh * 0.10)
            proposals.append(clip_box([x - pad_x, y - pad_y, x + bw + pad_x, y + bh + pad_y], w, h))

    return proposals


def _propose_bare_allen_keys(img_bgr, gray, hsv, lab):
    """
    v5 Bare Allen Key ('Allen Key (Without Cover)') Proposal Generator:
      - Captures bare chrome/steel Allen keys on wood/desks (kit_10, kit_11, overhead video),
        white phone screens/catalogs (calib_02, calib_03, ref_08), and colored workbenches.
      - Strictly rejects protruding matte-black zip-tie tails above red ziplock lines,
        desk border trim, and tall vertical cubicle/wall partition edges!
    """
    h, w = img_bgr.shape[:2]
    sf = max(0.35, min(h, w) / 768.0)
    proposals = []
    S, V = hsv[:, :, 1], hsv[:, :, 2]

    ymask = compute_yellow_sticker_mask(hsv, bgr=img_bgr, soft=True)
    ymask_dil = cv2.dilate(ymask, np.ones((7, 7), np.uint8))
    thin_red = compute_thin_red_zipper_mask(img_bgr, hsv)
    rmask_dil = cv2.dilate(np.maximum(compute_industrial_red_mask(img_bgr, hsv=hsv, lab=lab), thin_red), np.ones((5, 5), np.uint8))

    # Bridged horizontal red bag-zipper lines for local zip-tie tail suppression
    zipper_lines = []
    horiz_zip = cv2.morphologyEx(thin_red, cv2.MORPH_CLOSE, np.ones((max(5, int(9 * sf)), max(15, int(27 * sf))), np.uint8))
    nl_r, _, st_r, _ = cv2.connectedComponentsWithStats(horiz_zip)
    for ri in range(1, nl_r):
        rx, ry, rbw, rbh, _ = st_r[ri]
        if rbw >= int(48 * sf) and (rbw / float(max(1, rbh))) >= 3.2:
            zipper_lines.append((rx, rx + rbw, ry + rbh // 2))

    k_bh = max(11, int(19 * sf) | 1)
    kern_bh = np.ones((k_bh, k_bh), np.uint8)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern_bh)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kern_bh)
    chrome_spec = (th > 34) & (V > 190) & (S < 34)

    b_ch_a, r_ch_a = img_bgr[:, :, 0].astype(np.int16), img_bgr[:, :, 2].astype(np.int16)
    raw_paper = ((S < 78) & (V > 140) & ((b_ch_a - r_ch_a) >= -6)).astype(np.uint8) * 255
    raw_paper = cv2.morphologyEx(raw_paper, cv2.MORPH_OPEN, np.ones((27, 27), np.uint8))
    raw_paper = cv2.dilate(raw_paper, np.ones((5, 5), np.uint8))

    webcam_bare = (((th > 14) & (V > 145) & (S < 34)) | ((bh > 15) & (S < 52))) & (raw_paper == 0)

    valid_metallic_boxes = []
    for pass_idx, raw_cond in enumerate([
        (bh > 30) & (S < 95) & (ymask_dil == 0) & (rmask_dil == 0),
        ((bh > 25) | chrome_spec) & (S < 95) & (ymask_dil == 0) & (rmask_dil == 0),
        webcam_bare & (ymask_dil == 0) & (rmask_dil == 0),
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
            if (bw > 0.85 * w and bh_c > 0.85 * h) or area > int(0.28 * w * h):
                continue

            asp_c = bw / float(max(1, bh_c))
            # Reject outer camera-border strips, desk-to-wall seams, and tall cubicle partition edges!
            if (x <= int(0.03 * w) or (x + bw) >= int(0.95 * w)) and asp_c < 0.32 and bh_c > int(0.30 * h):
                continue
            if bh_c > int(0.58 * h) and asp_c < 0.30:
                continue

            # Local per-bag protruding matte-black zip-tie tail rejection!
            is_local_ziptie_tail = False
            cx_comp = x + bw * 0.5
            for zx1, zx2, zy in zipper_lines:
                if (zx1 - 14 <= cx_comp <= zx2 + 14) and (y < zy - int(6 * sf)) and ((y + bh_c) >= zy - int(36 * sf)):
                    if bw < 0.16 * w and float(np.percentile(V[labels == i], 85)) < 112.0:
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

            if pass_idx in (0, 1) and bh_c <= int(0.55 * h):
                valid_metallic_boxes.append([x, y, x + bw, y + bh_c, area, p90_v])

            # Reject straight matte-black loose zip-ties (kit_09 / loose desk zip-tie)
            if (minor / major) < 0.105 and p90_v < 118.0:
                continue

            if (minor / major) >= 0.090 and major >= 42.0 * sf:
                pad = max(3, int(6 * sf))
                proposals.append(clip_box([x - pad, y - pad, x + bw + pad, y + bh_c + pad], w, h))
                if pass_idx in (0, 1):
                    proposals.append(clip_box([x - 1, y - 1, x + bw + 1, y + bh_c + 1], w, h))

    # Bridge shiny bare-key arm + shaft fragments ONLY when spatially close (never across entire table height!)
    if len(valid_metallic_boxes) >= 2:
        top_frags = sorted(valid_metallic_boxes, key=lambda b: b[4], reverse=True)[:5]
        for idx_a in range(len(top_frags)):
            for idx_b in range(idx_a + 1, len(top_frags)):
                fa, fb = top_frags[idx_a], top_frags[idx_b]
                ux1, uy1 = min(fa[0], fb[0]), min(fa[1], fb[1])
                ux2, uy2 = max(fa[2], fb[2]), max(fa[3], fb[3])
                uw, uh = ux2 - ux1, uy2 - uy1
                # Gap between fragments must be small (< 35*sf) and union cannot be a tall wall seam!
                gap_x = max(0, max(fa[0], fb[0]) - min(fa[2], fb[2]))
                gap_y = max(0, max(fa[1], fb[1]) - min(fa[3], fb[3]))
                if gap_x <= int(35 * sf) and gap_y <= int(35 * sf):
                    if max(uw, uh) >= 62.0 * sf and min(uw, uh) >= 20.0 * sf and uh <= int(0.55 * h) and uw <= int(0.84 * w):
                        pad = max(3, int(6 * sf))
                        proposals.append(clip_box([ux1 - pad, uy1 - pad, ux2 + pad, uy2 + pad], w, h))
                        proposals.append(clip_box([ux1 - 1, uy1 - 1, ux2 + 1, uy2 + 1], w, h))

    # Local White/Light Card Interior Object Extractor (phone screens calib_02/03 & studio ref_08)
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

    return proposals


def _propose_multiscale_windows(img_bgr):
    h, w = img_bgr.shape[:2]
    proposals = []
    for rw, rh, sf in [(0.66, 0.22, 0.42), (0.40, 0.45, 0.42), (0.28, 0.36, 0.45)]:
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
    props.extend(_propose_cover_pouches(scan_img, gray, hsv))
    props.extend(_propose_bare_allen_keys(scan_img, gray, hsv, lab))
    if include_grid:
        props.extend(_propose_multiscale_windows(scan_img))

    dedup_thr = 0.86 if include_grid else 0.76
    max_k = 160 if include_grid else 105
    dedup = deduplicate_boxes(props, iou_thresh=dedup_thr, max_keep=max_k)
    if scale < 1.0:
        inv = 1.0 / scale
        dedup = [clip_box([b[0] * inv, b[1] * inv, b[2] * inv, b[3] * inv], w_orig, h_orig) for b in dedup]
    return dedup


# -------------------------------------------------------------------------
# Stage 2: Fast 412-D Multi-Modal + Pouch-Content Feature Extraction (5 Target Classes)
# -------------------------------------------------------------------------

def extract_allen_foreground_mask(patch_bgr, gray, hsv):
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    ymask_dil = cv2.dilate(compute_yellow_sticker_mask(hsv, bgr=patch_bgr, soft=True), np.ones((5, 5), np.uint8))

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
        mask = (((bh > 26) | ((th > 16) & (V > 155) & (S < 32))) & (S < 90) & (ymask_dil == 0)).astype(np.uint8) * 255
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
            if defects is not None:
                depths = sorted([float(d[3]) / 256.0 for d in defects.reshape(-1, 4)], reverse=True)
                if len(depths) >= 1:
                    max_defect_depth = depths[0]
                if len(depths) >= 2:
                    second_defect_depth = depths[1]
        except cv2.error:
            pass

    (cx, cy), (rw, rh), angle = cv2.minAreaRect(cnt)
    major = max(1.0, max(rw, rh))
    minor = max(1.0, min(rw, rh))
    rect_fill = float(best_area / (major * minor))
    minor_over_major = float(minor / major)
    major_norm = min(1.5, major / 64.0)

    fg_mask_single = np.zeros_like(mask_64)
    cv2.drawContours(fg_mask_single, [cnt], -1, 255, -1)
    fg_v = v_channel_64[fg_mask_single > 0]
    glint_p90 = float(np.percentile(fg_v, 90)) / 255.0 if len(fg_v) > 0 else 0.0
    glint_contrast = float(np.percentile(fg_v, 95) - np.percentile(fg_v, 20)) / 255.0 if len(fg_v) > 0 else 0.0

    hu = cv2.HuMoments(cv2.moments(cnt)).flatten()
    log_hu = [float(np.clip(-np.sign(val) * np.log10(abs(val) + 1e-12) / 12.0, -1.0, 1.0)) for val in hu[:6]]

    rot_angle = angle if rw >= rh else (angle + 90.0)
    M = cv2.getRotationMatrix2D((cx, cy), rot_angle, 1.0)
    M[0, 2] += 32.0 - cx
    M[1, 2] += 32.0 - cy
    aligned = cv2.warpAffine(fg_mask_single, M, (64, 64), flags=cv2.INTER_NEAREST)
    ys, xs = np.where(aligned > 0)
    if len(xs) >= 10:
        canon_32 = cv2.resize(aligned[max(0, ys.min()-2):min(64, ys.max()+3), max(0, xs.min()-2):min(64, xs.max()+3)], (32, 32), interpolation=cv2.INTER_AREA)
    else:
        canon_32 = np.zeros((32, 32), dtype=np.uint8)

    topo = np.array([
        float(best_area / (64.0 * 64.0)),
        solidity,
        circularity,
        elongation_p2a,
        min(1.0, max_defect_depth / (major + 1e-4)),
        min(1.0, second_defect_depth / (major + 1e-4)),
        minor_over_major,
        rect_fill,
        major_norm,
        min(3.0, float(hole_count)) / 3.0,
        float((mask_64 > 0).mean()),
        glint_p90,
        glint_contrast,
        *log_hu[:5],
    ], dtype=np.float32)  # 18-D
    return topo, canon_32


_K_BAR_H = np.array([[-1, -1, -1, -1, -1], [0, 0, 0, 0, 0], [2, 2, 2, 2, 2], [0, 0, 0, 0, 0], [-1, -1, -1, -1, -1]], dtype=np.float32) / 10.0
_K_BAR_V = _K_BAR_H.T


def compute_pouch_inspection_features(roi_bgr):
    """
    16-D Canonical Cover-Pouch & Allen-Key Presence Feature Extractor:
      - Canonicalizes 96x96 patch orientation so any thin red ziplock border sits at the top (y < 24).
      - Cleanly separates:
          * Class 1 'Allen Key (With Cover)' (pouch + sticker + metallic shaft/bend or diagonal bar on white card)
          * Class 3 'Only Cover' (pouch + sticker, background-subtracted metallic bar absent!)
          * Class 2 'Allen Key (Without Cover)' (bare metallic L-key with NO pouch/sticker/zipper!)
    """
    p = cv2.resize(roi_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    hsv0 = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    thin_r0 = compute_thin_red_zipper_mask(p, hsv0) > 0

    # Check which of the 4 borders (top, right, bottom, left) has the strongest red ziplock line
    edge_scores = [
        float(thin_r0[:24, :].mean()),       # 0: top (upright)
        float(thin_r0[:, 72:].mean()),       # 1: right -> rotate 90 CCW
        float(thin_r0[72:, :].mean()),       # 2: bottom -> rotate 180
        float(thin_r0[:, :24].mean()),       # 3: left -> rotate 270 CCW
    ]
    best_side = int(np.argmax(edge_scores))
    if edge_scores[best_side] >= 0.008 and best_side > 0:
        p = np.rot90(p, k=best_side).copy()

    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_u8 = g.astype(np.uint8)
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    bmr = p[:, :, 0].astype(np.int16) - p[:, :, 2].astype(np.int16)

    thin_r = compute_thin_red_zipper_mask(p, hsv)
    top_zip = thin_r[:26, :] > 0
    has_red_zipper = float(top_zip.mean())
    zip_cols = np.where(top_zip.any(axis=0))[0]
    zipper_span = float((zip_cols.max() - zip_cols.min()) / 96.0) if len(zip_cols) >= 6 else 0.0

    # Central yellow CAUTION sticker vs central smooth cool-white sticker card
    ymask_full = compute_yellow_sticker_mask(hsv, bgr=p, soft=True)
    ymask = np.zeros((96, 96), dtype=np.uint8)
    ymask[18:82, 10:86] = ymask_full[18:82, 10:86]
    yellow_frac = float((ymask > 0).mean())

    wmask = np.zeros((96, 96), dtype=np.uint8)
    w_cond = (S[20:78, 14:82] < 46) & (V[20:78, 14:82] > 136) & ((bmr[20:78, 14:82] >= 4) | (V[20:78, 14:82] > 176))
    wmask[20:78, 14:82] = (w_cond.astype(np.uint8)) * 255
    w_closed = cv2.morphologyEx(wmask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    white_card_frac = float((w_closed > 0).mean())

    # Check if white region touches outer 4px border of ROI (full-page Manual or white phone screen vs centered pouch card!)
    outer_white = ((S < 52) & (V > 140) & ((bmr >= -2) | (V > 178)))
    border_white_frac = float(np.concatenate([
        outer_white[:4, :].ravel(), outer_white[-4:, :].ravel(),
        outer_white[:, :4].ravel(), outer_white[:, -4:].ravel(),
    ]).mean())
    centered_white_card = max(0.0, white_card_frac - 0.55 * border_white_frac)
    pouch_sticker_score = max(yellow_frac, centered_white_card)

    # Diagonal metallic bar crossing directly across smooth white sticker card (kit_01!)
    w_inner = cv2.erode(w_closed, np.ones((7, 7), np.uint8))
    card_contrast = 0.0
    card_dark_bar = 0.0
    if np.count_nonzero(w_inner) > 180 and yellow_frac < 0.05:
        vals = g[w_inner > 0]
        p90, p75, p05 = float(np.percentile(vals, 90)), float(np.percentile(vals, 75)), float(np.percentile(vals, 5))
        card_contrast = min(1.5, (p90 - p05) / 100.0)
        card_dark_bar = float((vals < (p75 - 24.0)).mean())

    sticker_dil = cv2.dilate(np.maximum(ymask, w_closed), np.ones((7, 7), np.uint8))

    # Directional 2nd-derivative metallic bar ridge response (horizontal shaft & vertical short arm)
    rh = np.abs(cv2.filter2D(g, cv2.CV_32F, _K_BAR_H))
    rv = np.abs(cv2.filter2D(g, cv2.CV_32F, _K_BAR_V))
    bh_m = cv2.morphologyEx(g_u8, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)).astype(np.float32)
    th_m = cv2.morphologyEx(g_u8, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8)).astype(np.float32)

    valid = (sticker_dil == 0) & (S < 82)
    valid[:20, :] = False
    valid[93:, :] = False
    valid[:, :3] = False
    valid[:, 93:] = False
    valid[:42, 35:61] = False  # exclude top-center black zip-tie head/stem

    # Upper clear plastic reference zone (y in 18..36, outside zip-tie) measures background wood grain!
    ref_zone = (sticker_dil == 0) & (S < 82)
    ref_zone[:18, :] = False
    ref_zone[36:, :] = False
    ref_zone[:, 34:62] = False
    ref_zone[:, :5] = False
    ref_zone[:, 91:] = False

    n_ref = np.count_nonzero(ref_zone)
    ref_rh = float(np.percentile(rh[ref_zone], 90)) if n_ref > 25 else 4.5
    ref_rv = float(np.percentile(rv[ref_zone], 90)) if n_ref > 25 else 4.5
    ref_bh = float(np.percentile(bh_m[ref_zone], 90)) if n_ref > 25 else 10.0

    bot_zone = valid.copy()
    bot_zone[:54, :] = False
    n_bot = np.count_nonzero(bot_zone)
    bot_rh = float(np.percentile(rh[bot_zone], 95)) if n_bot > 25 else 0.0
    bot_bh = float(np.percentile(bh_m[bot_zone], 94)) if n_bot > 25 else 0.0
    bot_th = float(np.percentile(th_m[valid], 96)) if np.count_nonzero(valid) > 25 else 0.0

    bot_rh_excess = (bot_rh - ref_rh) / 32.0
    bot_bh_excess = (bot_bh - ref_bh) / 40.0

    hbar_px = ((rh > max(8.5, ref_rh * 1.35)) & valid).astype(np.uint8) * 255
    hbar_px = cv2.morphologyEx(hbar_px, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    nl_h, _, st_h, _ = cv2.connectedComponentsWithStats(hbar_px)
    max_w_bar = max([st_h[i][2] / 96.0 for i in range(1, nl_h) if st_h[i][4] >= 14], default=0.0)

    side_zone = valid.copy()
    side_zone[:, 26:70] = False
    vbar_px = ((rv > max(9.0, ref_rv * 1.45)) & side_zone).astype(np.uint8) * 255
    vbar_px = cv2.morphologyEx(vbar_px, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))
    nl_v, _, st_v, _ = cv2.connectedComponentsWithStats(vbar_px)
    max_h_arm = max([st_v[i][3] / 96.0 for i in range(1, nl_v) if st_v[i][4] >= 12], default=0.0)

    allen_in_pouch_score = float(
        max(0.0, bot_rh_excess) * 1.4
        + max_w_bar * 0.9
        + (0.85 if card_contrast > 0.65 else 0.0)
        + 0.35 * max_h_arm
    )
    is_bare_no_pouch = 1.0 if (zipper_span < 0.15 and yellow_frac < 0.04 and centered_white_card < 0.06) else 0.0

    return np.array([
        min(1.0, has_red_zipper * 12.0),
        zipper_span,
        yellow_frac,
        white_card_frac,
        centered_white_card,
        pouch_sticker_score,
        card_contrast,
        card_dark_bar,
        min(2.0, bot_rh / 32.0),
        min(2.0, ref_rh / 32.0),
        np.clip(bot_rh_excess, -1.5, 2.5),
        float(max_w_bar),
        float(max_h_arm),
        np.clip(bot_bh_excess, -1.5, 2.5),
        min(1.5, bot_th / 48.0),
        min(3.0, allen_in_pouch_score) + 0.0 * is_bare_no_pouch,  # index 411; bare flag encoded via zipper+sticker=0
    ], dtype=np.float32)  # 16-D


def extract_roi_features(roi_bgr):
    """
    Fast 412-D Multi-Modal Feature Vector for 5 Target Classes (+ Background Class 5):
      - 288-D Vectorized HOG (0..287)
      -  24-D HSV Histogram (288..311)
      -  34-D Geometry, Color, Skin, Paper, Ink & Metal-Symmetry Vector (312..345)
      -  18-D Contour Topology, Solidity, Defect Depth, Hole Count & Glint (346..363)
      -  32-D Canonical 32x32 PCA-Aligned Shape HOG (364..395)
      -  16-D Canonical Cover-Pouch & Allen-Key Presence Inspection Vector (396..411)
    """
    h_orig, w_orig = roi_bgr.shape[:2]
    aspect_wh = w_orig / float(max(1, h_orig))
    log_aspect = math.log(max(1e-3, aspect_wh))
    max_aspect = max(aspect_wh, 1.0 / max(1e-3, aspect_wh))

    patch = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)

    hog_vec = compute_hog_64(gray)

    h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [6], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [6], [0, 256]).flatten()
    hist_vec = np.concatenate([
        h_hist / (h_hist.sum() + 1e-6),
        s_hist / (s_hist.sum() + 1e-6),
        v_hist / (v_hist.sum() + 1e-6),
    ]).astype(np.float32)

    red_std = (compute_industrial_red_mask(patch, hsv=hsv, lab=lab, mode="standard") > 0).astype(np.float32)
    red_strict = (compute_industrial_red_mask(patch, hsv=hsv, lab=lab, mode="strict") > 0).astype(np.float32)
    skin_m = compute_skin_mask(patch).astype(np.float32)
    yellow_m = (compute_yellow_sticker_mask(hsv, bgr=patch, soft=True) > 0).astype(np.float32)

    red_total = float(red_std.mean())
    red_strict_total = float(red_strict.mean())
    red_top = float(red_std[:32, :].mean())
    red_bot = float(red_std[32:, :].mean())
    red_center = float(red_std[14:50, 14:50].mean())
    red_outer = max(0.0, (red_total * 4096.0 - red_std[14:50, 14:50].sum()) / (4096.0 - 36.0 * 36.0))

    skin_total = float(skin_m.mean())
    skin_center = float(skin_m[14:50, 14:50].mean())
    yellow_total = float(yellow_m.mean())
    yellow_center = float(yellow_m[16:48, 12:52].mean())

    S, V = hsv[:, :, 1], hsv[:, :, 2]
    b_bgr, r_bgr = patch[:, :, 0].astype(np.int16), patch[:, :, 2].astype(np.int16)
    paper_m = ((S < 78) & (V > 130) & ((b_bgr - r_bgr) >= -8)).astype(np.float32)
    paper_total = float(paper_m.mean())
    paper_inner = float(paper_m[10:54, 10:54].mean())

    bh_64 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    ink_m = ((bh_64 > 14) & (S < 85) & (yellow_m < 0.5)).astype(np.float32)
    ink_inner = float(ink_m[8:56, 8:56].mean())
    row_ink_profile = ink_m[8:56, 8:56].mean(axis=1)
    horiz_text_stripe_std = float(row_ink_profile.std())
    ink_top_half = float(ink_m[6:32, 8:56].mean())
    ink_bot_half = float(ink_m[32:58, 8:56].mean())

    lab_a_norm = float(lab[14:50, 14:50, 1].mean() - 128.0) / 64.0
    lab_ab_diff = float((lab[14:50, 14:50, 1].astype(np.float32) - lab[14:50, 14:50, 2].astype(np.float32)).mean()) / 64.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy) / 255.0
    metal_edge = gmag * ((S < 90).astype(np.float32))

    s = 16
    e_top = float(metal_edge[:s, :].mean())
    e_bot = float(metal_edge[64-s:, :].mean())
    e_left = float(metal_edge[:, :s].mean())
    e_right = float(metal_edge[:, 64-s:].mean())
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
        float(np.abs(gy[8:56, 8:56]).mean() / (np.abs(gx[8:56, 8:56]).mean() + 1.0)),
        float((b_bgr.mean() - r_bgr.mean()) / 64.0),
    ], dtype=np.float32)  # 34-D

    fg_mask_64 = extract_allen_foreground_mask(patch, gray, hsv)
    topo_vec, canon_32 = compute_contour_topology_features(fg_mask_64, V)
    canon_hog_vec = compute_hog_32(canon_32)
    pouch_vec = compute_pouch_inspection_features(roi_bgr)

    return np.concatenate([hog_vec, hist_vec, geom_vec, topo_vec, canon_hog_vec, pouch_vec])  # 412-D


def detect_objects_in_image(
    img_bgr,
    model_bundle,
    conf_thresh_fd=0.80,
    conf_thresh_ak=0.72,
    conf_thresh_cover=0.72,
    conf_thresh_man=0.80,
    nms_iou=0.34,
    max_scan_dim=576,
):
    """
    Ultra-Fast Single-Pass 5-Class ML Inference:
      - Class 0: Flow Detector
      - Class 1: Allen Key (With Cover)
      - Class 2: Allen Key (Without Cover)
      - Class 3: Only Cover
      - Class 4: WIKA Manual
    """
    h_img, w_img = img_bgr.shape[:2]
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

        # 16-D Pouch inspection features (indices 396..411)
        has_red_zip = float(fv[396])
        zip_span = float(fv[397])
        pouch_yellow = float(fv[398])
        pouch_white = float(fv[399])
        pouch_sticker = float(fv[401])
        card_contrast = float(fv[402])
        bot_rh_excess = float(fv[406])
        max_w_bar = float(fv[407])
        allen_pouch_score = float(fv[411])

        # Architectural vertical strip guard (wall corners, cubicle frames, desk seams)
        is_wall_strip = (h_box > 0.58 * h_img and aspect < 0.30) or (
            (box[0] <= int(0.03 * w_img) or box[2] >= int(0.95 * w_img)) and aspect < 0.32 and h_box > 0.30 * h_img
        )

        # Class 0: Fire Sprinkler Flow Detector
        if cid == 0 and conf >= conf_thresh_fd:
            if red_total >= 0.22 and (0.35 <= aspect <= 2.2):
                raw_dets.append({
                    "class_id": 0,
                    "class_name": CLASS_NAMES[0],
                    "short_label": SHORT_LABELS[0],
                    "confidence": conf,
                    "bbox": box,
                })

        # Class 1: Allen Key (With Cover) — must be a cover pouch WITH metallic Allen key evidence!
        elif cid == 1 and conf >= conf_thresh_ak and not is_wall_strip:
            has_cover_cue = (pouch_yellow >= 0.06) or (pouch_white >= 0.08) or (zip_span >= 0.22)
            has_allen_bar = (bot_rh_excess >= 0.04) or (max_w_bar >= 0.22) or (card_contrast >= 0.55) or (allen_pouch_score >= 0.38)
            if has_cover_cue and red_total <= 0.25 and (0.42 <= aspect <= 2.4):
                if has_allen_bar:
                    raw_dets.append({
                        "class_id": 1,
                        "class_name": CLASS_NAMES[1],
                        "short_label": SHORT_LABELS[1],
                        "confidence": conf,
                        "bbox": box,
                    })
                elif float(p[3]) >= 0.15 or (bot_rh_excess < -0.02 and max_w_bar < 0.16 and card_contrast < 0.45):
                    # Physical check shows pouch is empty -> reclassify cleanly to Class 3 'Only Cover'!
                    raw_dets.append({
                        "class_id": 3,
                        "class_name": CLASS_NAMES[3],
                        "short_label": SHORT_LABELS[3],
                        "confidence": max(0.75, conf),
                        "bbox": box,
                    })

        # Class 2: Allen Key (Without Cover) — bare L-shaped steel wrench WITHOUT cover pouch!
        elif cid == 2 and conf >= conf_thresh_ak and not is_wall_strip:
            is_ziptie = (minor_over_major > 0.0 and minor_over_major < 0.105 and glint_p90 < 0.46)
            has_pouch_around = (pouch_yellow >= 0.08) or (zip_span >= 0.30)
            high_conf_bare = (conf >= 0.86 and red_total <= 0.18 and not is_ziptie and not has_pouch_around)
            geom_bare = (
                skin_total <= 0.28
                and red_total <= 0.16
                and not is_ziptie
                and not has_pouch_around
                and fg_area_frac >= 0.015
                and solidity <= 0.82
                and circularity <= 0.58
                and holes < 1.5
            )
            if high_conf_bare or geom_bare:
                raw_dets.append({
                    "class_id": 2,
                    "class_name": CLASS_NAMES[2],
                    "short_label": SHORT_LABELS[2],
                    "confidence": conf,
                    "bbox": box,
                })

        # Class 3: Only Cover — empty ziplock cover pouch (yellow CAUTION or white card) WITHOUT Allen key!
        elif cid == 3 and conf >= conf_thresh_cover and not is_wall_strip:
            has_cover_cue = (pouch_yellow >= 0.06) or (pouch_white >= 0.08) or (zip_span >= 0.25 and pouch_sticker >= 0.05)
            clearly_has_allen = (bot_rh_excess >= 0.11 and max_w_bar >= 0.35) or (card_contrast >= 0.80)
            if has_cover_cue and red_total <= 0.22 and (0.45 <= aspect <= 2.3):
                if clearly_has_allen and float(p[1]) >= 0.15:
                    raw_dets.append({
                        "class_id": 1,
                        "class_name": CLASS_NAMES[1],
                        "short_label": SHORT_LABELS[1],
                        "confidence": max(0.76, conf),
                        "bbox": box,
                    })
                else:
                    raw_dets.append({
                        "class_id": 3,
                        "class_name": CLASS_NAMES[3],
                        "short_label": SHORT_LABELS[3],
                        "confidence": conf,
                        "bbox": box,
                    })

        # Class 4: WIKA Manual Booklet
        elif cid == 4 and conf >= conf_thresh_man:
            if (
                red_total <= 0.15
                and yellow_total <= 0.12
                and zip_span <= 0.28
                and paper_inner >= 0.24
                and ink_inner >= 0.014
                and (0.42 <= aspect <= 3.8)
            ):
                raw_dets.append({
                    "class_id": 4,
                    "class_name": CLASS_NAMES[4],
                    "short_label": SHORT_LABELS[4],
                    "confidence": conf,
                    "bbox": box,
                })

    return class_aware_nms(raw_dets, iou_thresh=nms_iou), len(valid_boxes)
