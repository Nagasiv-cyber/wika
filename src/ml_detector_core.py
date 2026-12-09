"""
High-Speed, 360-Degree Rotation & 3D Perspective-Invariant ML Object Detection Engine (v3):
  - Class 0: Fire Sprinkler Flow Detector (WIKA FSFD)
  - Class 1: Allen Key (Any 0-360 deg angle, 2D or 3D perspective 38-135 deg, thin/thick hex, bagged or on screen/table)
  - Class 2: Background / Hard Negative (Faces, Skin, Glasses, Phone UI/Text, Rooms, Pipes, Stickers, Glare)
"""

import os
import math
import cv2
import numpy as np


CLASS_NAMES = {
    0: "Fire Sprinkler Flow Detector",
    1: "Allen Key",
    2: "Background",
}


def compute_hog_64(gray_64, nbins=8):
    """Fast vectorized 288-D HOG descriptor compatible with OpenCV 4.x and 5.x."""
    gf = gray_64.astype(np.float32)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * nbins
    b0 = np.floor(ang).astype(np.int32) % nbins
    b1 = (b0 + 1) % nbins
    w1 = ang - np.floor(ang)
    w0 = 1.0 - w1

    cell_hists = np.zeros((4, 4, nbins), dtype=np.float32)
    for b in range(nbins):
        m_b = mag * ((b0 == b) * w0 + (b1 == b) * w1)
        cell_hists[:, :, b] = m_b.reshape(4, 16, 4, 16).sum(axis=(1, 3))

    blocks = []
    for r in range(3):
        for c in range(3):
            blk = cell_hists[r:r+2, c:c+2, :].ravel()
            norm = np.linalg.norm(blk) + 1e-5
            blk = np.minimum(blk / norm, 0.2)
            blk = blk / (np.linalg.norm(blk) + 1e-5)
            blocks.append(blk)
    return np.concatenate(blocks).astype(np.float32)


def compute_hog_32(gray_32, nbins=8):
    """Compact 32-D Principal-Axis Canonical HOG on a rotation-normalized 32x32 mask/patch."""
    gf = gray_32.astype(np.float32)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * nbins
    b0 = np.floor(ang).astype(np.int32) % nbins
    b1 = (b0 + 1) % nbins
    w1 = ang - np.floor(ang)
    w0 = 1.0 - w1

    cell_hists = np.zeros((2, 2, nbins), dtype=np.float32)
    for b in range(nbins):
        m_b = mag * ((b0 == b) * w0 + (b1 == b) * w1)
        cell_hists[:, :, b] = m_b.reshape(2, 16, 2, 16).sum(axis=(1, 3))
    vec = cell_hists.ravel()
    return (vec / (np.linalg.norm(vec) + 1e-5)).astype(np.float32)  # 32-D


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea <= 0:
        return 0.0
    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return float(interArea / float(areaA + areaB - interArea))


def clip_box(box, w, h):
    x1 = int(max(0, min(w - 2, round(box[0]))))
    y1 = int(max(0, min(h - 2, round(box[1]))))
    x2 = int(max(x1 + 1, min(w, round(box[2]))))
    y2 = int(max(y1 + 1, min(h, round(box[3]))))
    return [x1, y1, x2, y2]


def deduplicate_boxes(boxes, iou_thresh=0.86):
    if not boxes:
        return []
    arr = np.asarray(boxes, dtype=np.float32)
    ws = arr[:, 2] - arr[:, 0]
    hs = arr[:, 3] - arr[:, 1]
    valid = (ws >= 16) & (hs >= 16)
    arr = arr[valid]
    if len(arr) == 0:
        return []
    areas = (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])
    idxs = np.arange(len(arr))
    kept = []
    while len(idxs) > 0:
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
    for cid in [0, 1]:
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
                if inter / float(min(a1, a2)) >= containment_thresh:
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
        cond = (
            ((H <= 8) | (H >= 167))
            & (S >= 115)
            & (V >= 45)
            & ((r - g) >= 38)
            & (A >= 150)
            & ((A - B_lab) >= 10)
        )
    else:
        cond = (
            ((H <= 9) | (H >= 165))
            & (S >= 85)
            & (V >= 30)
            & ((r - g) >= 24)
            & (r * 100 >= (g + 1) * 138)
            & (A >= 141)
            & ((A - B_lab) >= 5)
        )
    return (cond.astype(np.uint8)) * 255


def compute_skin_mask(bgr):
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    Cr, Cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return (
        (Cr >= 135) & (Cr <= 175)
        & (Cb >= 77) & (Cb <= 127)
        & (H >= 3) & (H <= 28)
        & (S >= 28) & (S <= 170)
        & (V >= 45)
    )


def extract_allen_foreground_mask(roi_bgr, gray=None, hsv=None):
    """
    Universal Foreground Segmentation for an Allen Key inside ANY ROI:
      - Works on white/light cards or phone screens (dark/gray metallic tool on bright low-sat background)
      - Works on blue/colored workbenches & over-exposed screens (low-sat silver/white tool on saturated background)
      - Works on neutral gray/wood desks (strong local contrast / top-hat & black-hat metallic bar)
    """
    if gray is None:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if hsv is None:
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    H = hsv[:, :, 0]

    # Mode 1: Bright low-saturation background (white paper, catalog, or phone product card)
    white_px = (S < 58) & (V > 175)
    if white_px.mean() > 0.35:
        bg_val = float(np.percentile(gray[white_px], 75))
        fg = (gray.astype(np.float32) < (bg_val - 18.0)) & (S < 95)
        mask = (fg.astype(np.uint8)) * 255
    # Mode 2: Saturated colored background (e.g., blue table / bagged Allen key, including over-exposed V=255!)
    elif float(np.median(S)) > 75.0:
        not_yellow = ~((H >= 16) & (H <= 40) & (S >= 85) & (V >= 110))
        bg_sat = float(np.percentile(S, 70))
        fg = (S.astype(np.float32) < max(78.0, bg_sat - 55.0)) & (V > 80) & not_yellow
        mask = (fg.astype(np.uint8)) * 255
    # Mode 3: General neutral/textured surface -> Otsu / adaptive gradient-supported foreground
    else:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        bh = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
        th = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
        resp = np.maximum(bh, th)
        thr = max(18.0, float(np.percentile(resp, 80)))
        mask = ((resp >= thr) & (S < 90)).astype(np.uint8) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask


def compute_contour_topology_features(mask_64):
    """
    Computes 16-D 360-Degree Rotation & 3D-Perspective-Invariant Shape Topology Features
    from the dominant foreground contour inside mask_64, plus returns a 32x32 PCA/minAreaRect
    canonically-rotated mask!
    """
    cnt_res = cv2.findContours(mask_64, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contours = cnt_res[0] if len(cnt_res) == 2 else cnt_res[1]
    hierarchy = cnt_res[1] if len(cnt_res) == 2 else cnt_res[2]

    if not contours:
        return np.zeros(16, dtype=np.float32), np.zeros((32, 32), dtype=np.uint8)

    # Pick largest external contour that isn't purely a thin image-border artifact
    h_arr = hierarchy.reshape(-1, 4) if hierarchy is not None else None
    best_idx = -1
    best_area = 0.0
    for idx, c in enumerate(contours):
        if h_arr is not None and h_arr[idx][3] != -1:
            continue  # skip inner hole contours
        a = cv2.contourArea(c)
        if a > best_area:
            best_area = a
            best_idx = idx

    if best_idx < 0 or best_area < 20.0:
        return np.zeros(16, dtype=np.float32), np.zeros((32, 32), dtype=np.uint8)

    cnt = contours[best_idx]
    # Count interior holes belonging to this contour
    hole_count = 0
    hole_area = 0.0
    if h_arr is not None:
        child = int(h_arr[best_idx][2])
        while child != -1:
            ha = cv2.contourArea(contours[child])
            if ha >= 12.0:
                hole_count += 1
                hole_area += ha
            child = int(h_arr[child][0])

    perim = max(1.0, cv2.arcLength(cnt, True))
    hull = cv2.convexHull(cnt)
    hull_area = max(1.0, cv2.contourArea(hull))
    solidity = float(best_area / hull_area)  # Allen key: ~0.10..0.70 (concave wedge!); Solid box/circle: >0.85!
    circularity = float((4.0 * math.pi * best_area) / (perim * perim))  # Thin/bent bar has low circularity (<0.45)
    elongation_p2a = min(15.0, float((perim * perim) / (4.0 * math.pi * best_area))) / 15.0

    # Convexity defect analysis: an L-shaped / 3D bent wrench has ONE dominant deep concavity (the inner bend!)
    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    max_defect_depth = 0.0
    second_defect_depth = 0.0
    if hull_idx is not None and len(hull_idx) >= 4 and len(cnt) >= 5:
        try:
            defects = cv2.convexityDefects(cnt, hull_idx)
            if defects is not None and len(defects) > 0:
                def_arr = defects.reshape(-1, 4)
                depths = sorted([float(row[3]) / 256.0 for row in def_arr], reverse=True)
                max_defect_depth = depths[0] / 64.0
                if len(depths) > 1:
                    second_defect_depth = depths[1] / 64.0
        except cv2.error:
            pass

    # Dominant concavity dominance (1 deep inner bend vs many jagged defects on clutter/curtains/text)
    defect_dominance = max_defect_depth / (second_defect_depth + 0.04)

    # Oriented minimum-area bounding rectangle (rotation-invariant!)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(cnt)
    rw, rh = max(1.0, rw), max(1.0, rh)
    rot_aspect = max(rw, rh) / min(rw, rh)
    rot_fill = float(best_area / (rw * rh))

    # 7 Rotation- & Scale-Invariant Log-Hu Moments
    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = np.array([
        -math.copysign(1.0, h_val) * math.log10(abs(h_val) + 1e-12) / 12.0
        for h_val in hu[:6]
    ], dtype=np.float32)

    # Rotate clean single-contour mask by minAreaRect angle so longest axis is horizontal -> 32x32 canonical patch!
    clean_cnt_mask = np.zeros_like(mask_64)
    cv2.drawContours(clean_cnt_mask, [cnt], -1, 255, -1)
    rot_deg = angle if rw >= rh else (angle + 90.0)
    M = cv2.getRotationMatrix2D((cx, cy), rot_deg, 1.0)
    rotated = cv2.warpAffine(clean_cnt_mask, M, (64, 64), flags=cv2.INTER_NEAREST)
    ys, xs = np.where(rotated > 0)
    if len(xs) > 10:
        crop_rot = rotated[max(0, ys.min()-2):min(64, ys.max()+3), max(0, xs.min()-2):min(64, xs.max()+3)]
        canon_32 = cv2.resize(crop_rot, (32, 32), interpolation=cv2.INTER_AREA)
    else:
        canon_32 = cv2.resize(clean_cnt_mask, (32, 32), interpolation=cv2.INTER_AREA)

    topo_vec = np.concatenate([
        np.array([
            float(best_area / (64.0 * 64.0)),
            solidity,
            circularity,
            elongation_p2a,
            min(1.0, max_defect_depth),
            min(1.0, second_defect_depth),
            min(10.0, defect_dominance) / 10.0,
            min(8.0, rot_aspect) / 8.0,
            rot_fill,
            min(3.0, float(hole_count)) / 3.0,
        ], dtype=np.float32),
        hu_log,
    ])  # 16-D
    return topo_vec, canon_32


def _propose_red_housings(img_bgr, hsv, lab):
    h, w = img_bgr.shape[:2]
    proposals = []
    min_side = max(14, int(min(h, w) * 0.025))
    min_area = min_side * min_side

    for mode in ["standard", "strict"]:
        rmask = compute_industrial_red_mask(img_bgr, hsv=hsv, lab=lab, mode=mode)
        if np.count_nonzero(rmask) < min_area // 2:
            continue

        k_bridge_h = max(15, int(h * 0.045))
        for ksize in [(5, 5), (9, 9), (9, k_bridge_h)]:
            kern = cv2.getStructuringElement(cv2.MORPH_RECT, ksize)
            closed = cv2.morphologyEx(rmask, cv2.MORPH_CLOSE, kern)
            opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(opened)

            for i in range(1, num_labels):
                x, y, bw, bh, area = stats[i]
                if bw < min_side or bh < min_side or area < min_area:
                    continue
                aspect = bw / float(bh)
                if 0.35 <= aspect <= 2.2:
                    proposals.append(clip_box([x, y, x + bw, y + bh], w, h))
                    pad_x, pad_y = int(bw * 0.04), int(bh * 0.04)
                    proposals.append(clip_box([x - pad_x, y - pad_y, x + bw + pad_x, y + bh + pad_y], w, h))
                    proposals.append(clip_box([x - pad_x, y, x + bw + pad_x, y + int(bh * 1.16)], w, h))

                if bw > 0.62 * w and bh > 0.35 * h:
                    sub_gray = cv2.cvtColor(img_bgr[y:y+bh, x:x+bw], cv2.COLOR_BGR2GRAY)
                    sub_red = rmask[y:y+bh, x:x+bw] > 0
                    col_score = sub_gray.mean(axis=0) + 0.6 * (sub_red.mean(axis=0) * 255.0)
                    c_start, c_end = int(bw * 0.45), int(bw * 0.88)
                    if c_end > c_start + 8:
                        smooth = np.convolve(col_score, np.ones(9)/9.0, mode="same")
                        split_x = x + c_start + int(np.argmin(smooth[c_start:c_end]))
                        for margin in [0, int(0.06 * bw)]:
                            for sx1, sx2 in [(x, min(w, split_x + margin)), (max(0, split_x - margin), x + bw)]:
                                if sx2 - sx1 >= min_side * 2:
                                    sub_m = opened[y:y+bh, sx1:sx2]
                                    ys_sub, xs_sub = np.where(sub_m > 0)
                                    if len(ys_sub) > min_area // 2:
                                        proposals.append(clip_box([
                                            sx1 + int(xs_sub.min()),
                                            y + int(ys_sub.min()),
                                            sx1 + int(xs_sub.max()),
                                            y + int(ys_sub.max()),
                                        ], w, h))
    return proposals


def _merge_collinear_segments(segments, scale_factor=1.0):
    if len(segments) == 0:
        return []
    min_seg = 16.0 * scale_factor
    dist_tol = 14.0 * scale_factor
    gap_tol = 35.0 * scale_factor
    min_merged = 30.0 * scale_factor

    parsed = []
    for s in segments:
        x1, y1, x2, y2 = map(float, s)
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < min_seg:
            continue
        ang = math.atan2(dy, dx) % math.pi
        parsed.append([x1, y1, x2, y2, ang, length])

    parsed.sort(key=lambda item: item[5], reverse=True)
    used = [False] * len(parsed)
    merged = []

    for i in range(len(parsed)):
        if used[i]:
            continue
        x1, y1, x2, y2, ang, _ = parsed[i]
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux
        pts = [(x1, y1), (x2, y2)]
        used[i] = True

        for j in range(i + 1, len(parsed)):
            if used[j]:
                continue
            jx1, jy1, jx2, jy2, jang, _ = parsed[j]
            adiff = abs(ang - jang)
            adiff = min(adiff, math.pi - adiff)
            if math.degrees(adiff) > 8.5:
                continue
            mx, my = 0.5 * (jx1 + jx2), 0.5 * (jy1 + jy2)
            if abs((mx - x1) * nx + (my - y1) * ny) > dist_tol:
                continue
            projs_cur = [(px - x1) * ux + (py - y1) * uy for px, py in pts]
            pmin, pmax = min(projs_cur), max(projs_cur)
            jp1 = (jx1 - x1) * ux + (jy1 - y1) * uy
            jp2 = (jx2 - x1) * ux + (jy2 - y1) * uy
            if min(jp1, jp2) <= pmax + gap_tol and max(jp1, jp2) >= pmin - gap_tol:
                pts.extend([(jx1, jy1), (jx2, jy2)])
                used[j] = True

        projs = [((px - x1) * ux + (py - y1) * uy, px, py) for px, py in pts]
        projs.sort(key=lambda t: t[0])
        _, sx, sy = projs[0]
        _, ex, ey = projs[-1]
        mlen = math.hypot(ex - sx, ey - sy)
        if mlen >= min_merged:
            merged.append((sx, sy, ex, ey, ang, mlen))
    return merged


def _propose_allen_key_regions(img_bgr, gray, hsv):
    """
    v3 360-Degree & 3D-Perspective Allen Key Region Proposal Generator:
      Cue A: Local White/Light Sub-Region Interior Object Extractor (finds rotated/3D Allen keys
             on phone screens, product cards, or white paper even if the card is only 15% of the frame!)
      Cue B: Saturation-Drop & Over-Exposed Metallic Bar Extractor (finds silver/white over-exposed
             Allen keys on blue workbenches/bags like calib_01 and scene_07!)
      Cue C: Multi-Channel (CLAHE + Saturation) Generalized Bent-Arm Hough Pairing (38..138 deg!)
    """
    h, w = img_bgr.shape[:2]
    sf = max(0.42, min(h, w) / 768.0)
    proposals = []
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    H = hsv[:, :, 0]

    # --- Cue A: Local Bright/White Sub-Card Interior Object Detection ---
    # Detects any bright white card/paper/phone-screen sub-window (>= 4% of image area), fills its interior,
    # erodes slightly away from dark outer bezels, and extracts concave/elongated metallic objects inside!
    white_surf = ((S < 58) & (V > 175)).astype(np.uint8) * 255
    white_surf = cv2.morphologyEx(white_surf, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnt_res = cv2.findContours(white_surf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    w_contours = cnt_res[0] if len(cnt_res) == 2 else cnt_res[1]

    min_card_area = 0.04 * w * h
    for wc in w_contours:
        ca = cv2.contourArea(wc)
        if ca < min_card_area:
            continue
        card_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(card_mask, [wc], -1, 255, -1)
        # Erode 5px so outer black phone frame / wall edges don't merge with the interior object
        erode_k = max(5, int(9 * sf))
        inner_card = cv2.erode(card_mask, np.ones((erode_k, erode_k), np.uint8))
        if np.count_nonzero(inner_card) < 400:
            continue
        card_white_val = float(np.percentile(gray[white_surf > 0], 75))
        dark_in_card = ((gray.astype(np.float32) < card_white_val - 18.0) & (S < 95) & (inner_card > 0)).astype(np.uint8) * 255
        dark_in_card = cv2.morphologyEx(dark_in_card, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        dark_in_card = cv2.morphologyEx(dark_in_card, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        nl, _, st, _ = cv2.connectedComponentsWithStats(dark_in_card)
        for i in range(1, nl):
            x, y, bw, bh, area = st[i]
            if max(bw, bh) >= int(55 * sf) and min(bw, bh) >= int(22 * sf) and area >= int(260 * sf * sf):
                pad = max(6, int(10 * sf))
                proposals.append(clip_box([x - pad, y - pad, x + bw + pad, y + bh + pad], w, h))
                proposals.append(clip_box([x - 2, y - 2, x + bw + 2, y + bh + 2], w, h))

    # --- Cue B: Saturation-Drop & Achromatic Metallic Bar on Colored Surfaces (includes V=255 overexposure!) ---
    not_yellow = ~((H >= 16) & (H <= 40) & (S >= 85) & (V >= 110))
    # Local background saturation contrast: metallic/white bar has low S surrounded by high-S table/bag
    s_blur = cv2.GaussianBlur(S, (31, 31), 0)
    sat_drop = ((S < 78) & (V > 82) & ((s_blur.astype(np.int16) - S.astype(np.int16)) > 32) & not_yellow).astype(np.uint8) * 255
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    grad_s = cv2.morphologyEx(S, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    achrom = (((S < 72) & (V > 85) & ((grad > 16) | (grad_s > 24)) & not_yellow).astype(np.uint8) * 255) | sat_drop
    achrom = cv2.morphologyEx(achrom, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    nl, _, st, _ = cv2.connectedComponentsWithStats(achrom)
    for i in range(1, nl):
        x, y, bw, bh, area = st[i]
        if max(bw, bh) >= int(80 * sf) and min(bw, bh) >= int(24 * sf) and area >= int(420 * sf * sf):
            pad = max(5, int(8 * sf))
            proposals.append(clip_box([x, y, x + bw, y + bh], w, h))
            proposals.append(clip_box([x - pad, y - pad, x + bw + pad, y + bh + pad], w, h))

    # --- Cue C: Multi-Channel (CLAHE + Saturation) Generalized Bent-Arm Hough Pairing (38..138 deg!) ---
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    edges_g = cv2.Canny(cv2.GaussianBlur(clahe, (5, 5), 1.0), 45, 140)
    edges_s = cv2.Canny(cv2.GaussianBlur(S, (5, 5), 1.0), 45, 135)
    edges = cv2.bitwise_or(edges_g, edges_s)

    min_line = max(20, int(34 * sf))
    max_gap = max(10, int(22 * sf))
    raw_lines = cv2.HoughLinesP(edges, 1.0, np.pi / 180.0, threshold=max(24, int(36 * sf)), minLineLength=min_line, maxLineGap=max_gap)
    if raw_lines is not None and len(raw_lines) > 0:
        segs = raw_lines.reshape(-1, 4)[:220]
        merged = sorted(_merge_collinear_segments(segs, scale_factor=sf), key=lambda s: s[5], reverse=True)[:50]
        n = len(merged)
        min_long = 72.0 * sf
        min_short = 30.0 * sf
        corner_tol = 52.0 * sf
        pad1, pad2 = max(6, int(10 * sf)), max(12, int(18 * sf))

        added_pairs = 0
        for i in range(n):
            if added_pairs >= 16:
                break
            ax1, ay1, ax2, ay2, aang, alen = merged[i]
            for j in range(i + 1, n):
                bx1, by1, bx2, by2, bang, blen = merged[j]
                adiff = abs(aang - bang)
                adiff = min(adiff, math.pi - adiff)
                if not (38.0 <= math.degrees(adiff) <= 138.0):
                    continue
                long_arm, short_arm = max(alen, blen), min(alen, blen)
                if long_arm < min_long or short_arm < min_short or (long_arm / short_arm) > 8.2:
                    continue
                endsA = [(ax1, ay1), (ax2, ay2)]
                endsB = [(bx1, by1), (bx2, by2)]
                if min(math.hypot(pa[0] - pb[0], pa[1] - pb[1]) for pa in endsA for pb in endsB) <= corner_tol:
                    xs_all = [ax1, ax2, bx1, bx2]
                    ys_all = [ay1, ay2, by1, by2]
                    proposals.append(clip_box([min(xs_all) - pad1, min(ys_all) - pad1, max(xs_all) + pad1, max(ys_all) + pad1], w, h))
                    added_pairs += 1
                    if added_pairs >= 16:
                        break

    return proposals


def _propose_multiscale_windows(img_bgr):
    h, w = img_bgr.shape[:2]
    proposals = []
    specs = [
        (0.68, 0.16, 0.35),
        (0.38, 0.58, 0.35),
        (0.45, 0.45, 0.35),
        (0.16, 0.20, 0.45),
    ]
    for rw, rh, sf in specs:
        bw, bh = int(w * rw), int(h * rh)
        if bw < 26 or bh < 26:
            continue
        sx, sy = max(25, int(bw * sf)), max(25, int(bh * sf))
        for y in range(0, max(1, h - bh + 1), sy):
            for x in range(0, max(1, w - bw + 1), sx):
                proposals.append([x, y, x + bw, y + bh])
    return proposals


def propose_regions(img_bgr, include_grid=False, max_scan_dim=540):
    h_orig, w_orig = img_bgr.shape[:2]
    scale = float(max_scan_dim) / max(h_orig, w_orig) if max(h_orig, w_orig) > max_scan_dim else 1.0
    scan_img = cv2.resize(img_bgr, (int(w_orig * scale), int(h_orig * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr

    gray = cv2.cvtColor(scan_img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(scan_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(scan_img, cv2.COLOR_BGR2LAB)

    props = []
    props.extend(_propose_red_housings(scan_img, hsv, lab))
    props.extend(_propose_allen_key_regions(scan_img, gray, hsv))
    if include_grid:
        props.extend(_propose_multiscale_windows(scan_img))

    dedup_thr = 0.86 if include_grid else 0.74
    dedup = deduplicate_boxes(props, iou_thresh=dedup_thr)
    if scale < 1.0:
        inv = 1.0 / scale
        dedup = [clip_box([b[0] * inv, b[1] * inv, b[2] * inv, b[3] * inv], w_orig, h_orig) for b in dedup]
    return dedup


def extract_roi_features(bgr_roi):
    """
    Extracts a 388-D Multi-Modal Rotation- & Perspective-Invariant Feature Vector:
      - 288-D Appearance HOG (64x64)
      - 24-D Spatial Top/Bottom HSV Histograms
      - 28-D Chromatic (CIE-LAB red, YCrCb skin, yellow label) + Axis L-Edge descriptors
      - 16-D 360-Deg & 3D-Perspective-Invariant Contour Topology descriptors (Solidity, Convexity Defect,
             Circularity, minAreaRect Aspect/Fill, Hole Count, 6 Log-Hu Moments)
      - 32-D Principal-Axis Canonically-Rotated Foreground Mask HOG (32x32)
    """
    h_orig, w_orig = bgr_roi.shape[:2]
    if h_orig < 4 or w_orig < 4:
        return np.zeros(388, dtype=np.float32)

    patch = cv2.resize(bgr_roi, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)

    # 1. 288-D Appearance HOG
    gray_eq = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    hog_vec = compute_hog_64(gray_eq, nbins=8)

    # 2. 24-D Spatial HSV Histograms
    hist_feats = []
    for part in (hsv[:32, :], hsv[32:, :]):
        h_hist = cv2.calcHist([part], [0], None, [6], [0, 180]).flatten()
        s_hist = cv2.calcHist([part], [1], None, [3], [0, 256]).flatten()
        v_hist = cv2.calcHist([part], [2], None, [3], [0, 256]).flatten()
        hist_feats.extend([
            h_hist / (h_hist.sum() + 1e-5),
            s_hist / (s_hist.sum() + 1e-5),
            v_hist / (v_hist.sum() + 1e-5),
        ])
    hist_vec = np.concatenate(hist_feats).astype(np.float32)

    # 3. 28-D Domain Chromatic, Skin-Rejection & Metallic Descriptors
    aspect_wh = float(w_orig) / float(h_orig)
    aspect_hw = float(h_orig) / float(w_orig)
    log_aspect = math.log(max(1e-3, aspect_wh))
    max_aspect = max(aspect_wh, aspect_hw)

    rmask = (compute_industrial_red_mask(patch, hsv=hsv, lab=lab, mode="standard") > 0).astype(np.float32)
    rmask_strict = (compute_industrial_red_mask(patch, hsv=hsv, lab=lab, mode="strict") > 0).astype(np.float32)
    red_total = float(rmask.mean())
    red_strict_total = float(rmask_strict.mean())
    red_top = float(rmask[:32, :].mean())
    red_bot = float(rmask[32:, :].mean())
    red_center = float(rmask[14:50, 14:50].mean())
    red_outer = float(rmask.sum() - rmask[14:50, 14:50].sum()) / float(64*64 - 36*36)

    a_ch = lab[:, :, 1].astype(np.float32)
    b_ch = lab[:, :, 2].astype(np.float32)
    lab_a_norm = float((a_ch.mean() - 128.0) / 64.0)
    lab_ab_diff = float(np.percentile(a_ch - b_ch, 75) / 40.0)
    skin_mask = compute_skin_mask(patch).astype(np.float32)
    skin_total = float(skin_mask.mean())
    skin_center = float(skin_mask[12:52, 12:52].mean())

    ymask = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 105)).astype(np.float32)
    yellow_total = float(ymask.mean())
    yellow_center = float(ymask[12:52, 12:52].mean())
    wmask = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 195)).astype(np.float32)
    white_center = float(wmask[14:50, 14:50].mean())

    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy) / 1020.0
    achrom_weight = np.clip(1.0 - hsv[:, :, 1].astype(np.float32) / 140.0, 0.0, 1.0)
    not_too_dark = (hsv[:, :, 2] > 65).astype(np.float32)
    metal_edge = gmag * achrom_weight * not_too_dark

    s = 15
    horiz_energy = (np.abs(gy) / 1020.0) * achrom_weight * not_too_dark
    vert_energy = (np.abs(gx) / 1020.0) * achrom_weight * not_too_dark
    e_top = float(horiz_energy[:s, :].mean())
    e_bot = float(horiz_energy[64-s:, :].mean())
    e_left = float(vert_energy[:, :s].mean())
    e_right = float(vert_energy[:, 64-s:].mean())
    e_center = float(metal_edge[s:64-s, s:64-s].mean())
    h_max, h_min = max(e_top, e_bot), min(e_top, e_bot)
    v_max, v_min = max(e_left, e_right), min(e_left, e_right)
    l_asymmetry_ratio = (h_max + v_max) / (h_min + v_min + e_center + 0.015)
    rect_symmetry = (h_min + v_min) / (h_max + v_max + 0.015)

    c_tl = float(metal_edge[:s, :s].mean())
    c_tr = float(metal_edge[:s, 64-s:].mean())
    c_bl = float(metal_edge[64-s:, :s].mean())
    c_br = float(metal_edge[64-s:, 64-s:].mean())
    corners_sorted = sorted([c_tl, c_tr, c_bl, c_br], reverse=True)
    corner_peak_vs_opp = corners_sorted[0] / (corners_sorted[3] + 0.01)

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
        white_center,
        float(metal_edge.mean()),
        e_center,
        h_max,
        h_min,
        v_max,
        v_min,
        min(l_asymmetry_ratio, 10.0) / 10.0,
        rect_symmetry,
        min(corner_peak_vs_opp, 10.0) / 10.0,
        float(((hsv[:, :, 1] < 72) & (hsv[:, :, 2] > 85)).mean()),
        float((gmag > 0.08).mean()),
        float(gray.std() / 128.0),
    ], dtype=np.float32)

    # 4. 16-D Rotation/Perspective-Invariant Contour Topology + 32-D Canonical-Rotated Mask HOG
    fg_mask_64 = extract_allen_foreground_mask(patch, gray=gray, hsv=hsv)
    topo_vec, canon_32 = compute_contour_topology_features(fg_mask_64)
    canon_hog_vec = compute_hog_32(canon_32, nbins=8)

    return np.concatenate([hog_vec, hist_vec, geom_vec, topo_vec, canon_hog_vec])  # 388-D


def passes_physical_verification(roi_bgr, class_id):
    """
    v3 Rotation- & 3D-Perspective-Invariant Physical Verification Gate:
      - Rejects human skin/faces, eyeglasses (enclosed holes!), yellow stickers, circular icons,
        and solid 4-sided rectangles while ALLOWING Allen keys at ANY 0-360 deg diagonal angle
        or 3D perspective angle!
    """
    h, w = roi_bgr.shape[:2]
    if h < 16 or w < 16:
        return False
    small = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    skin_ratio = float(compute_skin_mask(small).mean())

    if class_id == 0:
        red_ratio = float((compute_industrial_red_mask(small, mode="standard") > 0).mean())
        aspect = w / float(h)
        if red_ratio < 0.22 or skin_ratio > 0.22 or not (0.38 <= aspect <= 2.1):
            return False
        return True

    if class_id == 1:
        if skin_ratio > 0.16:
            return False
        # Must not be predominantly red housing or yellow caution sticker core
        red_ratio = float((compute_industrial_red_mask(small, mode="standard") > 0).mean())
        if red_ratio > 0.20:
            return False
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        yellow_core = float(((hsv[12:52, 12:52, 0] >= 18) & (hsv[12:52, 12:52, 0] <= 38) & (hsv[12:52, 12:52, 1] > 105)).mean())
        if yellow_core > 0.18:
            return False

        # Rotation-invariant concave bent-bar topology verification!
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        fg_mask = extract_allen_foreground_mask(small, gray=gray, hsv=hsv)
        topo_vec, _ = compute_contour_topology_features(fg_mask)
        fg_area_frac = topo_vec[0]
        solidity = topo_vec[1]
        circularity = topo_vec[2]
        max_defect = topo_vec[4]
        holes = topo_vec[9] * 3.0

        # Solid rectangles/circles/buttons have solidity > 0.78 or circularity > 0.55;
        # Eyeglasses/hollow frames have enclosed holes >= 2 or solidity > 0.78!
        if fg_area_frac < 0.025 or solidity > 0.77 or circularity > 0.55 or holes >= 1.5:
            return False
        # Must have a genuine concave bend defect (inner L/V wedge)
        if max_defect < 0.16:
            return False
        return True

    return False


def detect_objects_in_image(img_bgr, model_bundle, conf_thresh_fd=0.78, conf_thresh_ak=0.75, nms_iou=0.32, max_scan_dim=440):
    proposals = propose_regions(img_bgr, include_grid=False, max_scan_dim=max_scan_dim)
    if not proposals:
        return [], 0

    total_props = len(proposals)
    feats = []
    valid_boxes = []

    # Ultra-fast 32x32 chromatic pre-rejection of human skin & solid yellow labels (<0.05ms/box)
    # Computes the 388-D feature vector ONCE per surviving proposal (zero duplicate contour/warp work!).
    for box in proposals:
        x1, y1, x2, y2 = box
        roi = img_bgr[y1:y2, x1:x2]
        if roi.shape[0] < 14 or roi.shape[1] < 14:
            continue
        tiny = cv2.resize(roi, (32, 32), interpolation=cv2.INTER_NEAREST)
        if float(compute_skin_mask(tiny).mean()) > 0.22:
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

        # Read pre-computed physical & topology features directly from fv (indices 312..356)!
        red_total = float(fv[315])       # geom_vec[3]
        skin_total = float(fv[323])      # geom_vec[11]
        yellow_center = float(fv[326])   # geom_vec[14]
        fg_area_frac = float(fv[340])    # topo_vec[0]
        solidity = float(fv[341])        # topo_vec[1]
        circularity = float(fv[342])     # topo_vec[2]
        max_defect = float(fv[344])      # topo_vec[4]
        holes = float(fv[349]) * 3.0     # topo_vec[9]

        if cid == 0 and conf >= conf_thresh_fd:
            if red_total >= 0.22 and skin_total <= 0.22 and (0.38 <= aspect <= 2.1):
                raw_dets.append({
                    "class_id": 0,
                    "class_name": CLASS_NAMES[0],
                    "short_label": "Flow Detector",
                    "confidence": conf,
                    "bbox": box,
                })
        elif cid == 1 and conf >= conf_thresh_ak:
            if (
                skin_total <= 0.16
                and red_total <= 0.20
                and yellow_center <= 0.18
                and fg_area_frac >= 0.025
                and solidity <= 0.77
                and circularity <= 0.55
                and holes < 1.5
                and max_defect >= 0.16
            ):
                raw_dets.append({
                    "class_id": 1,
                    "class_name": CLASS_NAMES[1],
                    "short_label": "Allen Key",
                    "confidence": conf,
                    "bbox": box,
                })

    return class_aware_nms(raw_dets, iou_thresh=nms_iou), len(valid_boxes)
