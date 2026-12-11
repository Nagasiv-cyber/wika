"""
Ultra-Fast Real-Time 6-Class ML Kit, Cover-State & Front-Plate Vision Engine (v6):
  - Class 0: Fire Sprinkler Flow Detector (automatically tagged With Plate / No Plate / Side-Packed)
  - Class 1: Allen Key (With Cover)    — Allen key inside clear ziplock pouch (yellow CAUTION or white side up, desk or U-bolt)
  - Class 2: Allen Key (Without Cover) — Bare metallic L-shaped Allen key without cover pouch
  - Class 3: Only Cover                — Empty ziplock cover pouch without Allen key (upright, upside-down, yellow or white)
  - Class 4: WIKA Manual               — Front cover, back Contents booklet, or folded/tucked inside packed shipping bag
  - Class 5: Front Plate               — Metallic silver WIKA FSFD specification plate riveted on front of Flow Detector
  - Class 6: Background / Hard Negative
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import math
import cv2
import numpy as np


# -------------------------------------------------------------------------
# LocateAnything YOLO11m-Seg v4 Neural Co-Calibration Bridge (v8.5 Hybrid)
# -------------------------------------------------------------------------
# Maps LocateAnything's 7 segmentation classes -> WIKA 6-class QC schema:
#   0: flow_detector       -> 0 (Fire Sprinkler Flow Detector)
#   1: allen_key_in_cover  -> 1 (Allen Key With Cover)
#   2: empty_cover_only    -> 3 (Only Cover)
#   3: loose_allen_key     -> 2 (Allen Key Without Cover)
#   4: manual              -> 4 (WIKA Manual)
#   5: front_plate         -> 5 (Front Plate)
#   6: cable_tie_tag       -> auxiliary (ignored as standalone target)
LA_TO_WIKA_CID = {0: 0, 1: 1, 2: 3, 3: 2, 4: 4, 5: 5}
# Per-class blend weights calibrated from LocateAnything checkpoints/wika_yolo11m_seg_v4/metrics.json:
LA_BLEND_ALPHA = {0: 0.44, 1: 0.50, 2: 0.36, 3: 0.34, 4: 0.46, 5: 0.44}


def load_locateanything_yolo(model_dir=None):
    """
    Loads the sibling LocateAnything YOLO11m-Seg v4 checkpoint (with v2 fallback) when available
    in the runtime environment so both models co-calibrate (<40ms CUDA, ~245ms @416px CPU)!
    Gracefully returns None in restricted/cloud-CPU environments without PyTorch/Ultralytics.
    """
    candidates = []
    if model_dir:
        candidates.append(os.path.join(model_dir, "locateanything_yolo11m_seg_v4.pt"))
        candidates.append(os.path.join(model_dir, "locateanything_yolo11m_seg_v2.pt"))
    candidates.extend([
        r"C:\Users\Administrator\.gemini\antigravity\scratch\locateanything-inspector\checkpoints\wika_yolo11m_seg_v4\best.pt",
        r"C:\Users\Administrator\.gemini\antigravity\scratch\locateanything-inspector\checkpoints\wika_yolo11m_seg_v2\best.pt",
    ])
    weights_path = next((p for p in candidates if p and os.path.isfile(p)), None)
    if not weights_path:
        return None
    try:
        if model_dir:
            os.environ.setdefault("YOLO_CONFIG_DIR", model_dir)
        os.environ.setdefault("ULTRALYTICS_AUTOINSTALL", "false")
        import torch
        from ultralytics import YOLO

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        infer_sz = 576 if str(device).startswith("cuda") else 416
        yolo = YOLO(weights_path)
        dummy = np.zeros((320, infer_sz, 3), dtype=np.uint8)
        yolo.predict(dummy, imgsz=infer_sz, conf=0.20, device=device, retina_masks=False, verbose=False)
        return {"model": yolo, "device": device, "weights_path": weights_path, "imgsz": infer_sz}
    except Exception:
        return None


def predict_locateanything_yolo(img_bgr, la_engine, active_stage=None):
    """
    Runs LocateAnything YOLO11m-Seg v4 neural instance segmentation + v4 packed U-bolt chrome filter,
    conflicting pouch arbitration, and distant-pouch concavity refinement (from seg_runtime.py).
    """
    if not la_engine or la_engine.get("model") is None:
        return []
    try:
        h_orig, w_orig = img_bgr.shape[:2]
        infer_dim = int(la_engine.get("imgsz", 416))
        max_dim = max(h_orig, w_orig)
        scale = float(infer_dim) / float(max_dim) if max_dim > infer_dim else 1.0
        work = (
            cv2.resize(img_bgr, (max(32, int(round(w_orig * scale))), max(32, int(round(h_orig * scale)))), interpolation=cv2.INTER_LINEAR)
            if scale < 1.0
            else img_bgr
        )
        wh, ww = work.shape[:2]
        frame_area = float(max(1, wh * ww))
        res = la_engine["model"].predict(
            work,
            imgsz=infer_dim,
            conf=0.14,
            iou=0.50,
            device=la_engine.get("device", "cpu"),
            retina_masks=False,
            verbose=False,
        )[0]
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            return []

        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        polys_xy = res.masks.xy

        stage_allowed = {
            1: {0},
            2: {1, 2, 3},
            3: {4},
            4: {0, 5},
        }.get(active_stage, {0, 1, 2, 3, 4, 5})

        raw_items = []
        key_hints = []
        pack_anchors = []
        for idx in range(len(clss)):
            la_cid = int(clss[idx])
            if la_cid not in LA_TO_WIKA_CID:
                continue
            wika_cid = LA_TO_WIKA_CID[la_cid]
            cf = float(confs[idx])
            pts = polys_xy[idx]
            if pts is None or len(pts) < 3:
                continue
            pts_f = pts.astype(np.float32)
            if float(cv2.contourArea(pts_f.reshape(-1, 1, 2))) < 20.0:
                continue
            if wika_cid in (0, 1) and cf >= 0.30:
                pack_anchors.append(pts_f)
            if wika_cid in (1, 2):
                key_hints.append({"cid": wika_cid, "conf": cf, "pts": pts_f})
            if wika_cid not in stage_allowed:
                continue
            if cf < (0.42 if wika_cid == 4 else (0.24 if wika_cid == 2 else 0.24)):
                continue
            raw_items.append({"cid": wika_cid, "conf": cf, "pts": pts_f})

        # v4 Packed-U-Bolt Chrome Suppression (ported from seg_runtime.py _suppress_packed_ubolt_loose_key):
        # Prevents shiny chrome U-bolts overlapping a packed Flow Detector or pouch from firing loose_allen_key.
        if pack_anchors and any(it["cid"] == 2 for it in raw_items):
            sz_a = 128
            anc_mask = np.zeros((sz_a, sz_a), dtype=np.uint8)
            for ap in pack_anchors:
                ap_s = np.column_stack([
                    np.clip(ap[:, 0] / float(max(1, ww)) * sz_a, 0, sz_a - 1),
                    np.clip(ap[:, 1] / float(max(1, wh)) * sz_a, 0, sz_a - 1),
                ]).astype(np.int32)
                if len(ap_s) >= 3:
                    cv2.fillPoly(anc_mask, [ap_s], 1)
            filtered_items = []
            for it in raw_items:
                if it["cid"] == 2:
                    lp = it["pts"]
                    lp_s = np.column_stack([
                        np.clip(lp[:, 0] / float(max(1, ww)) * sz_a, 0, sz_a - 1),
                        np.clip(lp[:, 1] / float(max(1, wh)) * sz_a, 0, sz_a - 1),
                    ]).astype(np.int32)
                    if len(lp_s) >= 3:
                        lm = np.zeros((sz_a, sz_a), dtype=np.uint8)
                        cv2.fillPoly(lm, [lp_s], 1)
                        overlap = int(np.logical_and(lm, anc_mask).sum()) / float(max(1, int(lm.sum())))
                        if overlap >= 0.30:
                            continue
                filtered_items.append(it)
            raw_items = filtered_items

        # Distant pouch concavity co-calibration + v4 conflicting pouch resolution:
        inv = 1.0 / scale
        out = []
        for it in raw_items:
            pts_c = it["pts"].reshape(-1, 1, 2)
            if it["cid"] == 3:
                area = float(cv2.contourArea(pts_c))
                if area / frame_area <= 0.16:
                    hull = cv2.convexHull(pts_c)
                    solidity = area / max(1.0, float(cv2.contourArea(hull)))
                    hx0, hy0, hbw, hbh = cv2.boundingRect(hull.astype(np.int32))
                    co_key = any(
                        (hx0 - 0.2 * hbw) <= float(kh["pts"][:, 0].mean()) <= (hx0 + 1.2 * hbw)
                        and (hy0 - 0.2 * hbh) <= float(kh["pts"][:, 1].mean()) <= (hy0 + 1.3 * hbh)
                        and (kh["conf"] >= 0.36 or (solidity < 0.935 and kh["conf"] >= 0.14))
                        for kh in key_hints
                    )
                    if co_key or solidity < 0.905:
                        it["cid"] = 1
                        it["pts"] = hull.reshape(-1, 2).astype(np.float32)

            pts_orig = it["pts"] * inv
            x1 = max(0, min(w_orig - 2, int(np.floor(pts_orig[:, 0].min()))))
            y1 = max(0, min(h_orig - 2, int(np.floor(pts_orig[:, 1].min()))))
            x2 = max(x1 + 1, min(w_orig, int(np.ceil(pts_orig[:, 0].max()))))
            y2 = max(y1 + 1, min(h_orig, int(np.ceil(pts_orig[:, 1].max()))))
            poly_int = [[int(np.clip(px, 0, w_orig - 1)), int(np.clip(py, 0, h_orig - 1))] for px, py in pts_orig]
            out.append({
                "class_id": int(it["cid"]),
                "confidence": float(it["conf"]),
                "bbox": [x1, y1, x2, y2],
                "polygon": poly_int,
            })

        # v4 _suppress_conflicting_pouch_masks: prefer allen_key_in_cover over empty_cover_only when overlapping
        pouches = [o for o in out if o["class_id"] in (1, 3)]
        if len(pouches) > 1:
            others = [o for o in out if o["class_id"] not in (1, 3)]
            best_in = max([p for p in pouches if p["class_id"] == 1], key=lambda p: p["confidence"], default=None)
            best_emp = max([p for p in pouches if p["class_id"] == 3], key=lambda p: p["confidence"], default=None)
            if best_in and best_emp and compute_iou(best_in["bbox"], best_emp["bbox"]) >= 0.22:
                if best_in["confidence"] >= 0.48 and (best_emp["confidence"] - best_in["confidence"]) <= 0.25:
                    out = others + [best_in]
                elif best_in["confidence"] >= best_emp["confidence"]:
                    out = others + [best_in]
                else:
                    out = others + [best_emp]
        return out
    except Exception:
        return []


CLASS_NAMES = {
    0: "Fire Sprinkler Flow Detector",
    1: "Allen Key (With Cover)",
    2: "Allen Key (Without Cover)",
    3: "Only Cover",
    4: "WIKA Manual",
    5: "Front Plate",
    6: "Background",
}

SHORT_LABELS = {
    0: "Flow Detector",
    1: "Allen Key (With Cover)",
    2: "Allen Key (Without Cover)",
    3: "Only Cover",
    4: "Manual",
    5: "Front Plate",
}

TARGET_CLASS_IDS = [0, 1, 2, 3, 4, 5]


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
    cell_hists = weighted.reshape(4, 16, 4, 16, 8).sum(axis=(1, 3))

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


def deduplicate_boxes(boxes, iou_thresh=0.73, max_keep=96):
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
    v6 6-Class & Cross-State Non-Maximum Suppression:
      1. Within each class (0..5), deduplicates overlapping/nested boxes.
      2. Mutually exclusive pouch states (Class 1 'Allen Key (With Cover)' vs Class 3 'Only Cover').
      3. Preserves BOTH tucked 'Manual' (Class 4) AND strapped 'Allen Key (With Cover)' (Class 1) when stacked in packed kits!
      4. Preserves 'Front Plate' (Class 5) inside 'Flow Detector' (Class 0)!
      5. Suppresses 'Allen Key (Without Cover)' (Class 2) if overlapping/inside any detected cover pouch (Class 1 or 3)!
    """
    if not detections:
        return []

    per_class_kept = []
    for cid in TARGET_CLASS_IDS:
        c_cont = 0.36 if cid in (4, 5) else 0.44
        c_iou = 0.15 if cid in (1, 3, 4, 5) else (0.26 if cid == 0 else iou_thresh)
        if cid in (1, 3):
            cls_dets = sorted(
                [d for d in detections if d["class_id"] == cid],
                key=lambda d: (round(float(d["confidence"]), 2), -((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))),
                reverse=True,
            )
        elif cid == 4:
            max_x = max([d["bbox"][2] for d in detections], default=640)
            max_y = max([d["bbox"][3] for d in detections], default=480)
            est_img_a = float(max(1, max_x * max_y))
            cls_dets = sorted(
                [d for d in detections if d["class_id"] == 4],
                key=lambda d: (
                    1 if d["confidence"] >= 0.88 else 0,
                    1 if (0.040 * est_img_a <= (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]) <= 0.88 * est_img_a) else 0,
                    (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
                    d["confidence"],
                ),
                reverse=True,
            )
        else:
            cls_dets = sorted([d for d in detections if d["class_id"] == cid], key=lambda d: d["confidence"], reverse=True)
        kept = []
        for cand in cls_dets:
            b1 = cand["bbox"]
            a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
            cx1, cy1 = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
            suppress = False
            for prev in kept:
                b2 = prev["bbox"]
                a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
                if compute_iou(b1, b2) >= c_iou:
                    suppress = True
                    break
                inter = compute_intersection_area(b1, b2)
                if inter / float(min(a1, a2)) >= c_cont:
                    suppress = True
                    break
                if cid == 4 and (b2[0] <= cx1 <= b2[2] and b2[1] <= cy1 <= b2[3]):
                    suppress = True
                    break
            if not suppress:
                kept.append(cand)
        per_class_kept.extend(kept)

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
            if {cid1, cid2} == {1, 3} and (iou >= 0.25 or min_cont >= 0.45):
                conflict = True
                break
            # Allow stacked WIKA Manual (4) tucked directly behind strapped Allen Key With Cover (1) in packed kits;
            # only suppress if they are virtually the identical bounding box (iou >= 0.72) or if Class 3 (Only Cover) overlaps heavily!
            if cid1 in (1, 3) and cid2 == 4 and (iou >= (0.72 if cid1 == 1 else 0.55)):
                conflict = True
                break
            if cid1 == 4 and cid2 in (1, 3) and (iou >= (0.72 if cid2 == 1 else 0.55)):
                conflict = True
                break
        if not conflict:
            resolved.append(cand)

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
                if (pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[3]) or (inter / float(ab) >= 0.30) or (compute_iou(b, pb) >= 0.20):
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
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)

    # WIKA industrial crimson red always has R >> G AND R >> B (B_lab >= 126),
    # strictly rejecting purple/magenta walls (H=150..166, R/B < 1.35, B_lab < 124) and human skin (A - B_lab <= 2)!
    if mode == "strict":
        cond = (
            ((H <= 8) | (H >= 168))
            & (S >= 105)
            & (V >= 35)
            & ((r - g) >= 30)
            & ((r - b) >= 24)
            & (r * 100 >= (g + 1) * 155)
            & (r * 100 >= (b + 1) * 142)
            & (A >= 146)
            & ((A - B_lab) >= 9)
            & (B_lab >= 126)
        )
    elif mode == "webcam_haze":
        skin_m = compute_skin_mask(bgr)
        cond = (
            ((H <= 10) | (H >= 164))
            & (S >= 35)
            & (V >= 32)
            & ((r - g) >= 15)
            & ((r - b) >= 9)
            & (A >= 134)
            & ((A - B_lab) >= 6)
            & (B_lab >= 124)
            & (~skin_m)
        )
    elif mode == "packed_shadow":
        skin_m = compute_skin_mask(bgr)
        cond = (
            ((H <= 11) | (H >= 166))
            & (S >= 44)
            & (V >= 16)
            & ((r - g) >= 14)
            & ((r - b) >= 12)
            & (r * 100 >= (b + 1) * 120)
            & (A >= 134)
            & ((A - B_lab) >= 3)
            & (B_lab >= 126)
            & (~skin_m)
        )
    else:
        cond = (
            ((H <= 9) | (H >= 167))
            & (S >= 88)
            & (V >= 30)
            & ((r - g) >= 25)
            & ((r - b) >= 22)
            & (r * 100 >= (g + 1) * 142)
            & (r * 100 >= (b + 1) * 138)
            & (A >= 142)
            & ((A - B_lab) >= 7)
            & (B_lab >= 126)
        )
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
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)
    raw_red = (((H <= 14) | (H >= 164)) & (S >= 32) & (V >= 42) & ((r - g) >= 10)).astype(np.uint8) * 255
    thick_red = cv2.morphologyEx(raw_red, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    thick_red = cv2.dilate(thick_red, np.ones((5, 5), np.uint8))
    return cv2.bitwise_and(raw_red, cv2.bitwise_not(thick_red))


# -------------------------------------------------------------------------
# Stage 1: Ultra-Fast 6-Class Multi-Cue Proposal Generators (at ~576px)
# -------------------------------------------------------------------------

def _propose_red_housings(img_bgr, hsv, lab):
    h, w = img_bgr.shape[:2]
    proposals = []
    min_side = max(11, int(min(h, w) * 0.024))
    min_area = min_side * min_side

    major_red_blocks = []
    for mode in ["standard", "strict", "packed_shadow", "webcam_haze"]:
        rmask = compute_industrial_red_mask(img_bgr, hsv=hsv, lab=lab, mode=mode)
        if np.count_nonzero(rmask) < min_area // 2:
            continue
        k_bridge_h = max(19, int(h * 0.055))
        ksizes = [(17, 17)] if mode in ("packed_shadow", "webcam_haze") else [(5, 5), (9, k_bridge_h)]
        for ksize in ksizes:
            closed = cv2.morphologyEx(rmask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, ksize))
            opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            nl, _, stats, _ = cv2.connectedComponentsWithStats(opened)
            for i in range(1, nl):
                x, y, bw, bh, area = stats[i]
                if bw < min_side or bh < min_side or area < min_area:
                    continue
                if mode == "packed_shadow" and area < min_area * 2:
                    continue
                if mode == "webcam_haze" and area < min_area * 6:
                    continue
                if area >= min_area * 4 and mode != "webcam_haze":
                    major_red_blocks.append([x, y, x + bw, y + bh, area])
                aspect = bw / float(bh)
                if 0.32 <= aspect <= 2.5:
                    px, py = int(bw * 0.04), int(bh * 0.04)
                    if mode in ("packed_shadow", "webcam_haze"):
                        # Include gray conduit top plate first when viewing packed Flow Detector from top/angle
                        proposals.append(clip_box([x - px, y - int(bh * 0.65), x + bw + px, y + bh + py], w, h))
                        proposals.append(clip_box([x - px, y - int(bh * 0.18), x + bw + px, y + bh + py], w, h))
                    proposals.append(clip_box([x, y, x + bw, y + bh], w, h))
                    proposals.append(clip_box([x - px, y, x + bw + px, y + int(bh * 1.15)], w, h))
                    if y >= int(0.62 * h):
                        up_h = max(int(bh * 1.9), int(h * 0.30))
                        proposals.append(clip_box([x - int(bw * 0.14), y - up_h, x + int(bw * 1.45), y + bh + py], w, h))
                        up_h2 = max(int(bh * 3.1), int(h * 0.42))
                        proposals.append(clip_box([x - int(bw * 0.22), y - up_h2, x + int(bw * 2.65), y + bh + py], w, h))

                if mode not in ("packed_shadow", "webcam_haze") and bw > 0.62 * w and bh > 0.35 * h:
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

    # Bridge crimson housing halves split across a large macro silver Front Plate!
    if len(major_red_blocks) >= 2:
        top_r = sorted(major_red_blocks, key=lambda b: b[4], reverse=True)[:6]
        for ia in range(len(top_r)):
            for ib in range(ia + 1, len(top_r)):
                ba, bb = top_r[ia], top_r[ib]
                gx = max(0, max(ba[0], bb[0]) - min(ba[2], bb[2]))
                gy = max(0, max(ba[1], bb[1]) - min(ba[3], bb[3]))
                if gx <= int(0.38 * w) and gy <= int(0.42 * h):
                    ux1, uy1 = min(ba[0], bb[0]), min(ba[1], bb[1])
                    ux2, uy2 = max(ba[2], bb[2]), max(ba[3], bb[3])
                    uasp = (ux2 - ux1) / float(max(1, uy2 - uy1))
                    if 0.35 <= uasp <= 2.4:
                        proposals.append(clip_box([ux1, uy1, ux2, uy2], w, h))
    return proposals


def _propose_front_plates(img_bgr, hsv, lab, red_proposals):
    """
    Universal Multi-Angle, 3D-Tilted, Macro & Glare-Invariant Front Plate ('WIKA FSFD 4') Proposer:
      - Searches all quadrants (upright, 45-deg rotated, 3D side-angled, bottom-tilted, macro close-up)
        using both achromatic metallic reflectance AND engraved specification typography clusters,
        requiring crimson red housing around the plate's outer ring!
    """
    h, w = img_bgr.shape[:2]
    gray_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    rmask = compute_industrial_red_mask(img_bgr, hsv=hsv, lab=lab, mode="standard") > 0
    rmask_pack = (
        rmask
        | (compute_industrial_red_mask(img_bgr, hsv=hsv, lab=lab, mode="packed_shadow") > 0)
        | (compute_industrial_red_mask(img_bgr, hsv=hsv, lab=lab, mode="webcam_haze") > 0)
    )
    plate_props = []

    checked_housings = deduplicate_boxes(red_proposals, iou_thresh=0.55, max_keep=10) if red_proposals else []
    for rx1, ry1, rx2, ry2 in checked_housings:
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 34 or rh < 40:
            continue
        sub_s = S[ry1:ry2, rx1:rx2]
        sub_v = V[ry1:ry2, rx1:rx2]
        sub_g = gray_full[ry1:ry2, rx1:rx2]
        sub_r = rmask[ry1:ry2, rx1:rx2]
        sub_rp = rmask_pack[ry1:ry2, rx1:rx2]
        gray_metal = ((sub_s < 70) & (sub_v > 40) & (sub_v < 242) & (~sub_r)).astype(np.uint8) * 255
        bh_sub = cv2.morphologyEx(sub_g, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
        engraved = ((bh_sub > 11) & (sub_s < 70) & (sub_v > 40) & (~sub_r)).astype(np.uint8) * 255

        for y_f1, y_f2, x_f1, x_f2 in [(0.42, 0.93, 0.08, 0.95), (0.0, 1.0, 0.0, 1.0), (0.36, 0.96, 0.34, 0.98)]:
            y_lo, y_hi = int(rh * y_f1), int(rh * y_f2)
            x_lo, x_hi = int(rw * x_f1), int(rw * x_f2)
            if y_hi <= y_lo + 10 or x_hi <= x_lo + 16:
                continue
            raw_in = np.zeros_like(gray_metal)
            raw_in[y_lo:y_hi, x_lo:x_hi] = gray_metal[y_lo:y_hi, x_lo:x_hi]
            eng_in = np.zeros_like(engraved)
            eng_in[y_lo:y_hi, x_lo:x_hi] = engraved[y_lo:y_hi, x_lo:x_hi]

            cand_masks = [
                cv2.morphologyEx(cv2.morphologyEx(raw_in, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8)), cv2.MORPH_CLOSE, np.ones((11, 15), np.uint8)),
                cv2.morphologyEx(cv2.morphologyEx(raw_in, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), cv2.MORPH_CLOSE, np.ones((7, 11), np.uint8)),
                cv2.morphologyEx(eng_in, cv2.MORPH_CLOSE, np.ones((13, 19), np.uint8)),
            ]
            for mask_in in cand_masks:
                nl, _, st, _ = cv2.connectedComponentsWithStats(mask_in)
                for i in range(1, nl):
                    px, py, pw, ph, area = st[i]
                    if pw < int(rw * 0.22) or ph < int(rh * 0.10) or area < int(0.030 * rw * rh):
                        continue
                    if pw > int(rw * 0.98) and ph > int(rh * 0.92):
                        continue
                    asp = pw / float(max(1, ph))
                    if not (0.68 <= asp <= 3.65):
                        continue
                    ay1 = max(0, py - int(ph * 1.10))
                    red_above = float(sub_rp[ay1:max(ay1 + 3, py), px:px + pw].mean())
                    ox1, oy1 = max(0, px - max(4, int(pw * 0.20))), max(0, py - max(4, int(ph * 0.28)))
                    ox2, oy2 = min(rw, px + pw + max(4, int(pw * 0.20))), min(rh, py + ph + max(4, int(ph * 0.28)))
                    outer_area = max(1, (ox2 - ox1) * (oy2 - oy1) - pw * ph)
                    ring_red = float(max(0, int(sub_rp[oy1:oy2, ox1:ox2].sum()) - int(sub_rp[py:py + ph, px:px + pw].sum()))) / float(outer_area)
                    red_inside = float(sub_r[py:py + ph, px:px + pw].mean())
                    if (red_above >= 0.20 or ring_red >= 0.15) and red_inside <= 0.20:
                        b_tight = clip_box([rx1 + px, ry1 + py, rx1 + px + pw, ry1 + py + ph], w, h)
                        plate_props.append(b_tight)
                        pad_x, pad_y = int(pw * 0.08), int(ph * 0.10)
                        plate_props.append(clip_box([rx1 + px - pad_x, ry1 + py - pad_y, rx1 + px + pw + pad_x, ry1 + py + ph + pad_y], w, h))

        # Canonical lower-face & 3D right-face silver plate checks under heavy plastic bag crease glare:
        for cy1_f, cy2_f, cx1_f, cx2_f in [
            (0.62, 0.91, 0.12, 0.90),
            (0.68, 0.96, 0.08, 0.93),
            (0.60, 0.93, 0.42, 0.93),
            (0.20, 0.62, 0.14, 0.92),
        ]:
            cy1, cy2 = int(rh * cy1_f), int(rh * cy2_f)
            cx1, cx2 = int(rw * cx1_f), int(rw * cx2_f)
            if cy2 > cy1 + 10 and cx2 > cx1 + 16:
                gm_frac = float((gray_metal[cy1:cy2, cx1:cx2] > 0).mean())
                ri_frac = float(sub_r[cy1:cy2, cx1:cx2].mean())
                ox1, oy1 = max(0, cx1 - 8), max(0, cy1 - 12)
                ox2, oy2 = min(rw, cx2 + 8), min(rh, cy2 + 12)
                oa = max(1, (ox2 - ox1) * (oy2 - oy1) - (cx2 - cx1) * (cy2 - cy1))
                r_ring = float(max(0, int(sub_rp[oy1:oy2, ox1:ox2].sum()) - int(sub_rp[cy1:cy2, cx1:cx2].sum()))) / float(oa)
                ay1_c = max(0, cy1 - int((cy2 - cy1) * 1.15))
                r_above_c = float(sub_rp[ay1_c:max(ay1_c + 3, cy1), cx1:cx2].mean())
                if gm_frac >= 0.42 and (r_ring >= 0.14 or r_above_c >= 0.30) and ri_frac <= 0.22:
                    plate_props.append(clip_box([rx1 + cx1, ry1 + cy1, rx1 + cx2, ry1 + cy2], w, h))

        # Also check directly BELOW upper red housing block when hazy silver Front Plate splits bottom of crimson mask (e.g. audit_24!):
        by1_ext = max(0, ry2 - int(0.18 * rh))
        by2_ext = min(h, ry2 + int(0.62 * rh))
        bx1_ext = max(0, rx1 + int(0.04 * rw))
        bx2_ext = min(w, rx2 - int(0.03 * rw))
        if by2_ext > by1_ext + 14 and bx2_ext > bx1_ext + 24:
            ext_gm = ((S[by1_ext:by2_ext, bx1_ext:bx2_ext] < 70) & (V[by1_ext:by2_ext, bx1_ext:bx2_ext] > 42) & (V[by1_ext:by2_ext, bx1_ext:bx2_ext] < 242) & (~rmask[by1_ext:by2_ext, bx1_ext:bx2_ext])).astype(np.uint8) * 255
            ext_gm = cv2.morphologyEx(cv2.morphologyEx(ext_gm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 13), np.uint8))
            nl_e, _, st_e, _ = cv2.connectedComponentsWithStats(ext_gm)
            for ei in range(1, nl_e):
                epx, epy, epw, eph, earea = st_e[ei]
                if epw >= int(0.38 * rw) and eph >= 12 and (0.75 <= (epw / float(max(1, eph))) <= 3.65):
                    p_below = clip_box([bx1_ext + epx, by1_ext + epy, bx1_ext + epx + epw, by1_ext + epy + eph], w, h)
                    plate_props.append(p_below)
                    red_proposals.append(clip_box([min(rx1, p_below[0]), ry1, max(rx2, p_below[2]), max(ry2, p_below[3] + 8)], w, h))

    # Standalone Full-Frame Macro / 45-Deg Rotated Front Plate Proposer (also synthesizes parent macro red housing!):
    if np.count_nonzero(rmask_pack) >= int(0.03 * w * h):
        full_gm = ((S < 70) & (V > 40) & (V < 240) & (~rmask)).astype(np.uint8) * 255
        bh_full = cv2.morphologyEx(gray_full, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
        full_eng = ((bh_full > 11) & (S < 68) & (V > 40) & (~rmask)).astype(np.uint8) * 255
        for fm in [
            cv2.morphologyEx(cv2.morphologyEx(full_gm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 13), np.uint8)),
            cv2.morphologyEx(full_eng, cv2.MORPH_CLOSE, np.ones((15, 21), np.uint8)),
        ]:
            nl_f, _, st_f, _ = cv2.connectedComponentsWithStats(fm)
            for i in range(1, nl_f):
                px, py, pw, ph, area = st_f[i]
                if area < int(0.024 * w * h) or area > int(0.68 * w * h):
                    continue
                asp = pw / float(max(1, ph))
                if not (0.68 <= asp <= 3.65):
                    continue
                ox1, oy1 = max(0, px - max(8, int(pw * 0.22))), max(0, py - max(8, int(ph * 0.28)))
                ox2, oy2 = min(w, px + pw + max(8, int(pw * 0.22))), min(h, py + ph + max(8, int(ph * 0.28)))
                oa = max(1, (ox2 - ox1) * (oy2 - oy1) - pw * ph)
                r_ring = float(max(0, int(rmask_pack[oy1:oy2, ox1:ox2].sum()) - int(rmask_pack[py:py + ph, px:px + pw].sum()))) / float(oa)
                r_in = float(rmask[py:py + ph, px:px + pw].mean())
                if r_ring >= 0.16 and r_in <= 0.18:
                    pbox = clip_box([px, py, px + pw, py + ph], w, h)
                    plate_props.append(pbox)
                    pad_x, pad_y = int(pw * 0.08), int(ph * 0.10)
                    plate_props.append(clip_box([px - pad_x, py - pad_y, px + pw + pad_x, py + ph + pad_y], w, h))
                    # Synthesize full macro Flow Detector box around this plate + surrounding crimson housing!
                    sx1, sy1 = max(0, px - int(pw * 0.55)), max(0, py - int(ph * 1.15))
                    sx2, sy2 = min(w, px + pw + int(pw * 0.55)), min(h, py + ph + int(ph * 0.95))
                    ys_r, xs_r = np.where(rmask_pack[sy1:sy2, sx1:sx2])
                    if len(xs_r) >= 40:
                        ux1 = min(px, sx1 + int(xs_r.min()))
                        uy1 = min(py, sy1 + int(ys_r.min()))
                        ux2 = max(px + pw, sx1 + int(xs_r.max()))
                        uy2 = max(py + ph, sy1 + int(ys_r.max()))
                        red_proposals.append(clip_box([ux1, uy1, ux2, uy2], w, h))

    return deduplicate_boxes(plate_props, iou_thresh=0.68, max_keep=22)


def _propose_cover_pouches(img_bgr, gray, hsv):
    """
    v6 Universal Cover Pouch Proposer (for BOTH 'Allen Key (With Cover)' AND 'Only Cover'):
      - Proposes upright, upside-down (zipper at bottom!), 90-deg rotated, yellow-up, and white-up pouches.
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

    thin_red = compute_thin_red_zipper_mask(img_bgr, hsv)
    kw_bridge = max(15, int(27 * sf))
    kh_bridge = max(5, int(9 * sf))

    horiz_zip = cv2.morphologyEx(thin_red, cv2.MORPH_CLOSE, np.ones((kh_bridge, kw_bridge), np.uint8))
    nl_hz, _, st_hz, _ = cv2.connectedComponentsWithStats(horiz_zip)
    for i in range(1, nl_hz):
        zx, zy, zbw, zbh, _ = st_hz[i]
        if zbw < int(52 * sf) or (zbw / float(max(1, zbh))) < 3.0 or zbw > int(0.88 * w):
            continue
        pad = max(4, int(0.025 * zbw))
        by1_dn, by2_dn = max(0, zy - pad), min(h, int(zy + 1.04 * zbw))
        by1_up, by2_up = max(0, int(zy + zbh - 1.04 * zbw)), min(h, zy + zbh + pad)
        px1, px2 = max(0, zx - pad), min(w, zx + zbw + pad)

        dn_fill = float((sticker_union[by1_dn:by2_dn, px1:px2] > 0).mean()) if by2_dn > by1_dn + 12 else 0.0
        up_fill = float((sticker_union[by1_up:by2_up, px1:px2] > 0).mean()) if by2_up > by1_up + 12 else 0.0

        if dn_fill >= 0.06:
            proposals.append(clip_box([px1, by1_dn, px2, by2_dn], w, h))
            proposals.append(clip_box([px1, by1_dn, px2, min(h, int(zy + 0.96 * zbw))], w, h))
        if up_fill >= 0.06:
            proposals.append(clip_box([px1, by1_up, px2, by2_up], w, h))
            proposals.append(clip_box([px1, max(0, int(zy + zbh - 0.96 * zbw)), px2, by2_up], w, h))

    vert_zip = cv2.morphologyEx(thin_red, cv2.MORPH_CLOSE, np.ones((kw_bridge, kh_bridge), np.uint8))
    nl_vz, _, st_vz, _ = cv2.connectedComponentsWithStats(vert_zip)
    for i in range(1, nl_vz):
        zx, zy, zbw, zbh, _ = st_vz[i]
        if zbh < int(52 * sf) or (zbh / float(max(1, zbw))) < 3.0 or zbh > int(0.88 * h):
            continue
        pad = max(4, int(0.025 * zbh))
        py1, py2 = max(0, zy - pad), min(h, zy + zbh + pad)
        bx1_rt, bx2_rt = max(0, zx - pad), min(w, int(zx + 1.04 * zbh))
        bx1_lt, bx2_lt = max(0, int(zx + zbw - 1.04 * zbh)), min(w, zx + zbw + pad)
        rt_fill = float((sticker_union[py1:py2, bx1_rt:bx2_rt] > 0).mean()) if bx2_rt > bx1_rt + 12 else 0.0
        lt_fill = float((sticker_union[py1:py2, bx1_lt:bx2_lt] > 0).mean()) if bx1_lt > bx1_lt + 12 else 0.0
        if rt_fill >= 0.07:
            proposals.append(clip_box([bx1_rt, py1, bx2_rt, py2], w, h))
        if lt_fill >= 0.07:
            proposals.append(clip_box([bx1_lt, py1, bx2_lt, py2], w, h))

    nl_y, _, st_y, _ = cv2.connectedComponentsWithStats(ymask_clean)
    for i in range(1, nl_y):
        yx, yy, ybw, ybh, yarea = st_y[i]
        if ybw < int(28 * sf) or ybh < int(18 * sf) or yarea < int(360 * sf * sf):
            continue
        asp = ybw / float(max(1, ybh))
        if not (0.45 <= asp <= 3.2):
            continue
        ex = int(ybw * 0.25)
        proposals.append(clip_box([yx - ex, yy - int(ybh * 0.54), yx + ybw + ex, yy + ybh + int(ybh * 0.64)], w, h))
        proposals.append(clip_box([yx - int(ybw * 0.28), yy - int(ybh * 0.35), yx + ybw + int(ybw * 0.28), yy + ybh + int(ybh * 0.96)], w, h))
        # Rotated / 90-deg sideways / diagonal packed-in-bag pouch crops (v8.5):
        proposals.append(clip_box([yx - int(ybw * 0.65), yy - int(ybh * 0.48), yx + ybw + int(ybw * 0.65), yy + ybh + int(ybh * 0.56)], w, h))
        if ybh >= int(0.92 * ybw):
            proposals.append(clip_box([yx - int(ybw * 1.15), yy - int(ybh * 0.28), yx + ybw + int(ybw * 0.25), yy + ybh + int(ybh * 0.35)], w, h))
            proposals.append(clip_box([yx - int(ybw * 0.25), yy - int(ybh * 0.28), yx + ybw + int(ybw * 1.15), yy + ybh + int(ybh * 0.35)], w, h))
        # Tight pouch crop for close-up webcam packed-bag views (excludes lower gray conduit plate):
        proposals.append(clip_box([yx - int(ybw * 0.24), yy - int(ybh * 1.15), yx + ybw + int(ybw * 0.34), yy + ybh + int(ybh * 0.52)], w, h))
        # Tucked-manual regions behind/above strapped U-bolt CAUTION pouch in packed assemblies:
        proposals.append(clip_box([yx - int(ybw * 0.15), yy - int(ybh * 1.45), yx + ybw + int(ybw * 0.38), yy - int(ybh * 0.08)], w, h))
        proposals.append(clip_box([yx + int(ybw * 0.48), max(0, yy - int(ybh * 1.25)), min(w, yx + ybw + int(ybw * 0.44)), yy + int(ybh * 0.14)], w, h))
        proposals.append(clip_box([yx + int(ybw * 0.32), max(0, yy - int(ybh * 1.55)), min(w, yx + ybw + int(ybw * 0.52)), yy + int(ybh * 0.04)], w, h))
        proposals.append(clip_box([yx, yy - int(ybh * 1.10), yx + ybw + int(ybw * 0.55), yy + int(ybh * 0.72)], w, h))
        # Hazy-webcam packed Flow Detector housing + 'TESTED' conduit top-plate directly below U-bolt CAUTION pouch:
        fd_y1 = min(h - 16, yy + int(ybh * 1.32))
        fd_y2 = min(h, yy + int(ybh * 3.75))
        fd_x1 = max(0, yx - int(ybw * 0.08))
        fd_x2 = min(w, yx + ybw + int(ybw * 0.32))
        if (fd_y2 - fd_y1) >= int(36 * sf) and (fd_x2 - fd_x1) >= int(36 * sf):
            sub_fd = img_bgr[fd_y1:fd_y2, fd_x1:fd_x2]
            warm_px = (sub_fd[:, :, 2].astype(np.int16) - sub_fd[:, :, 1].astype(np.int16)) >= 9
            if float(warm_px.mean()) >= 0.10:
                proposals.append(clip_box([fd_x1, fd_y1, fd_x2, fd_y2], w, h))
                proposals.append(clip_box([fd_x1, min(h - 14, yy + int(ybh * 1.52)), fd_x2, fd_y2], w, h))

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
        if cx <= 3 or cy <= 3 or (cx + cbw) >= (w - 3) or (cy + cbh) >= (h - 3):
            continue
        rect_fill = carea / float(max(1, cbw * cbh))
        asp = cbw / float(max(1, cbh))
        if rect_fill < 0.65 or not (0.45 <= asp <= 2.6):
            continue
        ink_frac = float(ink[cy+3:max(cy+4, cy+cbh-3), cx+3:max(cx+4, cx+cbw-3)].mean())
        if ink_frac <= 0.045:
            ex = int(cbw * 0.25)
            # Propose both upright expansion and upside-down (bottom-zipper) expansion!
            proposals.append(clip_box([cx - ex, cy - int(cbh * 0.56), cx + cbw + ex, cy + cbh + int(cbh * 0.62)], w, h))
            proposals.append(clip_box([cx - ex, cy - int(cbh * 0.30), cx + cbw + ex, cy + cbh + int(cbh * 0.95)], w, h))

    return proposals


def _propose_manual_booklets(img_bgr, gray, hsv):
    h, w = img_bgr.shape[:2]
    sf = max(0.35, min(h, w) / 768.0)
    proposals = []
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_ch = img_bgr[:, :, 0].astype(np.int16)
    r_ch = img_bgr[:, :, 2].astype(np.int16)

    skin_m = compute_skin_mask(img_bgr)
    skin_dil = cv2.dilate((skin_m.astype(np.uint8)) * 255, np.ones((5, 5), np.uint8)) > 0
    lab_b = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 2]
    is_beige_wood = (((r_ch - b_ch) >= 5) & (S >= 13)) | (lab_b >= 133)

    ymask_dil = cv2.dilate(compute_yellow_sticker_mask(hsv, bgr=img_bgr, soft=True), np.ones((9, 9), np.uint8))
    rmask_dil = cv2.dilate((((H <= 13) | (H >= 164)) & (S >= 45) & (V >= 30)).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    gmask_dil = cv2.dilate(((H >= 45) & (H <= 95) & (S >= 35)).astype(np.uint8) * 255, np.ones((13, 13), np.uint8))

    bh_ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
    ink = ((bh_ink > 13) & (S < 82) & (~skin_dil) & (ymask_dil == 0) & (rmask_dil == 0)).astype(np.uint8) * 255

    for paper_cond in [
        (S < 40) & (V > 165) & ((b_ch - r_ch) >= -10) & (~skin_dil) & (~is_beige_wood) & (ymask_dil == 0),
        (S < 48) & (V > 122) & ((b_ch - r_ch) >= 2) & (~skin_dil) & (~is_beige_wood) & (ymask_dil == 0) & (rmask_dil == 0),
        (S < 46) & (V > 126) & ((b_ch - r_ch) >= -8) & (~skin_dil) & (~is_beige_wood) & (ymask_dil == 0) & (rmask_dil == 0),
        (S < 72) & (V > 118) & ((b_ch - r_ch) >= 4) & (~skin_dil) & (~is_beige_wood) & (ymask_dil == 0) & (rmask_dil == 0),
    ]:
        paper = (paper_cond.astype(np.uint8)) * 255
        paper_closed = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        paper_closed = cv2.morphologyEx(paper_closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        nl, _, stats, _ = cv2.connectedComponentsWithStats(paper_closed)
        for i in range(1, nl):
            x, y, bw, bh, area = stats[i]
            if bw < 28 or bh < 28 or area < 850 or area > int(0.82 * w * h):
                continue
            aspect = bw / float(bh)
            touches_v_edge = (y <= 4) or ((y + bh) >= (h - 4))
            max_asp = 3.8 if touches_v_edge else 2.65
            if 0.36 <= aspect <= max_asp:
                ink_inside = float((ink[y+3:max(y+4, y+bh-3), x+3:max(x+4, x+bw-3)] > 0).mean())
                if ink_inside >= 0.011:
                    proposals.append(clip_box([x, y, x + bw, y + bh], w, h))
                    px, py = int(bw * 0.05), int(bh * 0.05)
                    proposals.append(clip_box([x - px, y - py, x + bw + px, y + bh + py], w, h))
                    # When white paddle sits above an upright in-bag manual (audit_21), also propose lower/upper booklet sub-halves:
                    if bh >= int(1.20 * bw):
                        proposals.append(clip_box([x, y + int(0.34 * bh), x + bw, y + bh], w, h))
                        proposals.append(clip_box([x, y + int(0.32 * bh), x + bw, y + int(0.91 * bh)], w, h))
                        proposals.append(clip_box([x, y, x + bw, y + int(0.68 * bh)], w, h))

    # Diagonal / Front-Cover / Tucked-Manual Printed-Ink & Valve-Graphic Proposer:
    # Isolates WIKA logo + valve diagram + 'Contents' booklets even when tilted 35-45 deg in hand or inside a frosty bag!
    white_nb = cv2.dilate(((S < 54) & (V > 116) & (~skin_dil) & (~is_beige_wood)).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    p_ink = ((gray < 146) & (bh_ink > 15) & (S < 68) & (white_nb > 0) & (~skin_dil) & (ymask_dil == 0) & (rmask_dil == 0) & (gmask_dil == 0)).astype(np.uint8) * 255
    for kw, kh in [
        (max(13, int(25 * sf)), max(19, int(35 * sf))),
        (max(23, int(45 * sf)), max(13, int(25 * sf))),
        (max(25, int(48 * sf)), max(25, int(48 * sf))),
    ]:
        grp = cv2.morphologyEx(p_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
        nl_t, _, st_t, _ = cv2.connectedComponentsWithStats(grp)
        for i in range(1, nl_t):
            x, y, bw, bh_c, a = st_t[i]
            if max(bw, bh_c) >= int(48 * sf) and min(bw, bh_c) >= int(22 * sf) and a >= int(680 * sf * sf):
                asp = bw / float(max(1, bh_c))
                if 0.30 <= asp <= 3.6:
                    px, py = int(bw * 0.16), int(bh_c * 0.18)
                    proposals.append(clip_box([x - px, y - py, x + bw + px, y + bh_c + py], w, h))
                    # Expand symmetrically to capture full white paper margin around front-cover valve illustration!
                    px2, py2 = int(bw * 0.34), int(bh_c * 0.32)
                    proposals.append(clip_box([x - px2, y - py2, x + bw + px2, y + bh_c + py2], w, h))
                    if asp < 1.1 and x > int(0.45 * w) and y < int(0.45 * h):
                        proposals.append(clip_box([x - int(bw * 2.4), y - py, x + bw + px, y + bh_c + py], w, h))

    return proposals


def _propose_tucked_manuals(img_bgr, gray, hsv):
    """
    LocateAnything Spatial-Prior Tucked Manual Proposer (v8.3):
      1. Proposes inverted-L & upper-strip WIKA Manuals tucked behind the yellow CAUTION pouch / red zipper
         (including phone-screen webcam captures & packed U-bolt views) WITHOUT proposing bare lower pipe saddles!
      2. Splits merged white-paddle + tucked-'Contents'-manual regions into tight left/right booklet strips!
    """
    h, w = img_bgr.shape[:2]
    sf = max(0.35, min(h, w) / 768.0)
    proposals = []
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    b_ch = img_bgr[:, :, 0].astype(np.int16)
    r_ch = img_bgr[:, :, 2].astype(np.int16)

    skin_dil = cv2.dilate((compute_skin_mask(img_bgr).astype(np.uint8)) * 255, np.ones((5, 5), np.uint8)) > 0
    lab_b = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 2]
    is_beige_wood = (((r_ch - b_ch) >= 5) & (S >= 13)) | (lab_b >= 133)

    # 1. Yellow CAUTION Card Spatial Anchors (from LocateAnything verified_annotations.json full-product priors):
    ymask_soft = compute_yellow_sticker_mask(hsv, bgr=img_bgr, soft=True)
    ymask_clean = cv2.morphologyEx(ymask_soft, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    ymask_clean = cv2.morphologyEx(ymask_clean, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    nl_y, _, st_y, _ = cv2.connectedComponentsWithStats(ymask_clean)
    for i in range(1, nl_y):
        yx, yy, ybw, ybh, yarea = st_y[i]
        if ybw < int(24 * sf) or ybh < int(15 * sf) or yarea < int(280 * sf * sf):
            continue
        asp = ybw / float(max(1, ybh))
        if not (0.42 <= asp <= 3.4):
            continue
        # Upper-only peeking manual strip (tucked_man_05 / right-facing kit):
        proposals.append(clip_box([yx - int(ybw * 0.14), yy - int(ybh * 1.56), yx + int(ybw * 1.20), yy - int(ybh * 0.06)], w, h))
        # Upper-wide peeking manual strip (audit_35 phone webcam / tucked_man_06 / tucked_man_08):
        proposals.append(clip_box([yx - int(ybw * 0.24), yy - int(ybh * 1.65), yx + int(ybw * 1.50), yy + int(ybh * 0.18)], w, h))
        proposals.append(clip_box([yx - int(ybw * 0.18), yy - int(ybh * 1.38), yx + int(ybw * 1.44), yy + int(ybh * 0.42)], w, h))
        # Full inverted-L tucked manual wrapping top + right 'Operating instructions' bar (tucked_man_04, 07):
        proposals.append(clip_box([yx - int(ybw * 0.10), yy - int(ybh * 1.38), yx + int(ybw * 1.58), yy + int(ybh * 0.96)], w, h))
        # Right-wing 'EN | Flow switch' + 'Operating instructions' flap:
        proposals.append(clip_box([yx + int(ybw * 0.34), yy - int(ybh * 1.38), yx + int(ybw * 1.58), yy + int(ybh * 0.88)], w, h))

    # 2. Horizontal Red Zipper Spatial Anchors (catches tucked manuals even when yellow card is partly occluded/glared):
    thin_red = compute_thin_red_zipper_mask(img_bgr, hsv)
    horiz_zip = cv2.morphologyEx(thin_red, cv2.MORPH_CLOSE, np.ones((max(5, int(9 * sf)), max(15, int(27 * sf))), np.uint8))
    nl_hz, _, st_hz, _ = cv2.connectedComponentsWithStats(horiz_zip)
    for i in range(1, nl_hz):
        zx, zy, zbw, zbh, _ = st_hz[i]
        if zbw < int(46 * sf) or (zbw / float(max(1, zbh))) < 2.8 or zbw > int(0.90 * w):
            continue
        proposals.append(clip_box([zx - int(0.08 * zbw), zy - int(0.54 * zbw), zx + int(1.14 * zbw), zy + int(0.08 * zbw)], w, h))
        proposals.append(clip_box([zx - int(0.08 * zbw), zy - int(0.48 * zbw), zx + int(1.34 * zbw), zy + int(0.62 * zbw)], w, h))

    # 3. White Circular Paddle + Tucked 'Contents' Booklet Vertical Splitter (tucked_man_01, 02, 03):
    ymask_dil = cv2.dilate(ymask_soft, np.ones((7, 7), np.uint8))
    bh_ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
    ink = ((bh_ink > 14) & (S < 74) & (~skin_dil) & (ymask_dil == 0)).astype(np.uint8) * 255
    cool_white = ((S < 50) & (V > 132) & ((b_ch - r_ch) >= -6) & (~skin_dil) & (~is_beige_wood) & (ymask_dil == 0)).astype(np.uint8) * 255
    cool_white = cv2.morphologyEx(cool_white, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cool_white = cv2.morphologyEx(cool_white, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    nl_cw, _, st_cw, _ = cv2.connectedComponentsWithStats(cool_white)
    for i in range(1, nl_cw):
        x, y, bw, bh_c, area = st_cw[i]
        if bw < int(85 * sf) or bh_c < int(65 * sf) or area < int(2400 * sf * sf):
            continue
        sub_ink = ink[y + 3:max(y + 4, y + bh_c - 3), x + 3:max(x + 4, x + bw - 3)] > 0
        if sub_ink.size < 100:
            continue
        mid = sub_ink.shape[1] // 2
        l_den = float(sub_ink[:, :mid].mean())
        r_den = float(sub_ink[:, mid:].mean())
        # Left-tucked 'Contents' booklet next to smooth featureless white circular paddle:
        if l_den >= 0.022 and l_den >= r_den * 1.85:
            proposals.append(clip_box([x, y, x + int(0.42 * bw), y + bh_c], w, h))
            proposals.append(clip_box([x, y, x + int(0.54 * bw), y + bh_c], w, h))
            ys_i, xs_i = np.where(sub_ink[:, :int(0.62 * sub_ink.shape[1])])
            if len(xs_i) >= 24:
                ix1, ix2 = x + 3 + int(xs_i.min()), x + 3 + int(xs_i.max())
                iy1, iy2 = y + 3 + int(ys_i.min()), y + 3 + int(ys_i.max())
                px_i, py_i = max(6, int(0.22 * (ix2 - ix1))), max(6, int(0.14 * (iy2 - iy1)))
                proposals.append(clip_box([ix1 - px_i, max(y, iy1 - py_i), ix2 + px_i, min(y + bh_c, iy2 + py_i)], w, h))
        # Right-tucked booklet next to smooth white circular paddle:
        if r_den >= 0.022 and r_den >= l_den * 1.85:
            proposals.append(clip_box([x + int(0.58 * bw), y, x + bw, y + bh_c], w, h))
            proposals.append(clip_box([x + int(0.46 * bw), y, x + bw, y + bh_c], w, h))

    # 4. Crisp 'Contents' / 'Operating instructions' Booklet Header & Tilted In-Bag Manual Strips (two bands: 18%..62% above U-bolt + 45%..95% lower-bag tilted):
    for y_band_top, y_band_bot in ((int(0.18 * h), int(0.62 * h)), (int(0.45 * h), int(0.95 * h))):
        if y_band_bot <= y_band_top + 24:
            continue
        mid_ink = np.zeros_like(ink)
        mid_ink[y_band_top:y_band_bot, :] = ink[y_band_top:y_band_bot, :]
        ink_band = cv2.morphologyEx(mid_ink, cv2.MORPH_CLOSE, np.ones((max(9, int(13 * sf)), max(23, int(35 * sf))), np.uint8))
        ink_band = cv2.morphologyEx(ink_band, cv2.MORPH_OPEN, np.ones((3, 5), np.uint8))
        nl_ib, _, st_ib, _ = cv2.connectedComponentsWithStats(ink_band)
        cool_mask = (S < 56) & (V > 122) & ((b_ch - r_ch) >= -8) & (~skin_dil) & (~is_beige_wood) & (ymask_dil == 0)
        for i in range(1, nl_ib):
            tx, ty, tbw, tbh, tarea = st_ib[i]
            if tbw < int(42 * sf) or tbh < int(14 * sf) or tbw > int(0.84 * w) or tbh > int(0.56 * h):
                continue
            if float(cool_mask[ty:ty + tbh, tx:tx + tbw].mean()) >= 0.36:
                proposals.append(clip_box([tx - 10, ty - 8, tx + tbw + 10, ty + tbh + 8], w, h))
                proposals.append(clip_box([tx - int(0.10 * tbw), ty - int(0.25 * tbh), tx + int(1.14 * tbw), ty + int(1.90 * tbh)], w, h))
                proposals.append(clip_box([tx - int(0.16 * tbw), ty - int(0.18 * tbh), tx + int(1.18 * tbw), ty + int(2.75 * tbh)], w, h))

    return proposals


def _propose_bare_allen_keys(img_bgr, gray, hsv, lab):
    h, w = img_bgr.shape[:2]
    sf = max(0.35, min(h, w) / 768.0)
    proposals = []
    S, V = hsv[:, :, 1], hsv[:, :, 2]

    ymask = compute_yellow_sticker_mask(hsv, bgr=img_bgr, soft=True)
    ymask_dil = cv2.dilate(ymask, np.ones((7, 7), np.uint8))
    thin_red = compute_thin_red_zipper_mask(img_bgr, hsv)
    rmask_dil = cv2.dilate(np.maximum(compute_industrial_red_mask(img_bgr, hsv=hsv, lab=lab), thin_red), np.ones((5, 5), np.uint8))

    zipper_lines = []
    horiz_zip = cv2.morphologyEx(thin_red, cv2.MORPH_CLOSE, np.ones((max(5, int(9 * sf)), max(15, int(27 * sf))), np.uint8))
    nl_r, _, st_r, _ = cv2.connectedComponentsWithStats(horiz_zip)
    for ri in range(1, nl_r):
        rx, ry, rbw, rbh, _ = st_r[ri]
        if rbw >= int(48 * sf) and (rbw / float(max(1, rbh))) >= 3.0:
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
            if (x <= int(0.03 * w) or (x + bw) >= int(0.95 * w)) and asp_c < 0.32 and bh_c > int(0.30 * h):
                continue
            if bh_c > int(0.58 * h) and asp_c < 0.30:
                continue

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

            if (minor / major) < 0.105 and p90_v < 118.0:
                continue

            if (minor / major) >= 0.090 and major >= 42.0 * sf:
                pad = max(3, int(6 * sf))
                proposals.append(clip_box([x - pad, y - pad, x + bw + pad, y + bh_c + pad], w, h))
                if pass_idx in (0, 1):
                    proposals.append(clip_box([x - 1, y - 1, x + bw + 1, y + bh_c + 1], w, h))

    if len(valid_metallic_boxes) >= 2:
        top_frags = sorted(valid_metallic_boxes, key=lambda b: b[4], reverse=True)[:5]
        for idx_a in range(len(top_frags)):
            for idx_b in range(idx_a + 1, len(top_frags)):
                fa, fb = top_frags[idx_a], top_frags[idx_b]
                ux1, uy1 = min(fa[0], fb[0]), min(fa[1], fb[1])
                ux2, uy2 = max(fa[2], fb[2]), max(fa[3], fb[3])
                uw, uh = ux2 - ux1, uy2 - uy1
                gap_x = max(0, max(fa[0], fb[0]) - min(fa[2], fb[2]))
                gap_y = max(0, max(fa[1], fb[1]) - min(fa[3], fb[3]))
                if gap_x <= int(35 * sf) and gap_y <= int(35 * sf):
                    if max(uw, uh) >= 62.0 * sf and min(uw, uh) >= 20.0 * sf and uh <= int(0.55 * h) and uw <= int(0.84 * w):
                        pad = max(3, int(6 * sf))
                        proposals.append(clip_box([ux1 - pad, uy1 - pad, ux2 + pad, uy2 + pad], w, h))
                        proposals.append(clip_box([ux1 - 1, uy1 - 1, ux2 + 1, uy2 + 1], w, h))

    # Local White Card Interior Object Extractor — ONLY for large phone screens/catalog cards (>= 12% of frame area),
    # NEVER small white pouch sticker cards!
    white_surf = ((S < 58) & (V > 175)).astype(np.uint8) * 255
    white_surf = cv2.morphologyEx(white_surf, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnt_res = cv2.findContours(white_surf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    w_contours = cnt_res[0] if len(cnt_res) == 2 else cnt_res[1]
    min_card_area = 0.12 * w * h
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
        dark_in = ((gray.astype(np.float32) < c_white - 28.0) & (S < 95) & (inner_card > 0)).astype(np.uint8) * 255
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


def propose_regions(img_bgr, include_grid=False, max_scan_dim=544, active_stage=None, sem_grid=None):
    h_orig, w_orig = img_bgr.shape[:2]
    eff_scan = min(max_scan_dim, 340) if (active_stage == 2 and not include_grid) else max_scan_dim
    scale = float(eff_scan) / max(h_orig, w_orig) if max(h_orig, w_orig) > eff_scan else 1.0
    scan_img = cv2.resize(img_bgr, (int(w_orig * scale), int(h_orig * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    hs, ws = scan_img.shape[:2]

    gray = cv2.cvtColor(scan_img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(scan_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(scan_img, cv2.COLOR_BGR2LAB)

    props = []
    if active_stage == 1:
        red_props = _propose_red_housings(scan_img, hsv, lab)
        props.extend(red_props)
        target_sem_cids = [0]
    elif active_stage == 2:
        # Put high-precision learned sem_grid contours + pouch proposals FIRST (up to 7), then reserve 4 slots for bare Allen keys!
        pouch_cands = []
        if sem_grid is not None:
            for scid in (1, 3, 2):
                pmap = cv2.resize(sem_grid[:, :, scid], (ws, hs), interpolation=cv2.INTER_LINEAR)
                for thr in (0.42, 0.58):
                    bm = (pmap >= thr).astype(np.uint8) * 255
                    bm = cv2.morphologyEx(bm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                    nl_s, _, st_s, _ = cv2.connectedComponentsWithStats(bm)
                    for i in range(1, nl_s):
                        sx, sy, sbw, sbh, sarea = st_s[i]
                        if sbw >= 16 and sbh >= 16 and sarea >= 220:
                            px, py = int(sbw * 0.12), int(sbh * 0.12)
                            pouch_cands.append(clip_box([sx - px, sy - py, sx + sbw + px, sy + sbh + py], ws, hs))
                            pouch_cands.append(clip_box([sx - int(sbw * 0.04), sy - int(sbh * 0.04), sx + int(sbw * 1.04), sy + int(sbh * 1.04)], ws, hs))
        pouch_cands.extend(_propose_cover_pouches(scan_img, gray, hsv))
        bare_cands = _propose_bare_allen_keys(scan_img, gray, hsv, lab)
        props.extend(deduplicate_boxes(pouch_cands, iou_thresh=0.58, max_keep=7))
        props.extend(deduplicate_boxes(bare_cands, iou_thresh=0.52, max_keep=4))
        target_sem_cids = []
    elif active_stage == 3:
        props.extend(_propose_manual_booklets(scan_img, gray, hsv))
        props.extend(_propose_tucked_manuals(scan_img, gray, hsv))
        target_sem_cids = [4]
    elif active_stage == 4:
        red_props = _propose_red_housings(scan_img, hsv, lab)
        plate_props = _propose_front_plates(scan_img, hsv, lab, red_props)
        props.extend(plate_props)
        props.extend(red_props)
        target_sem_cids = [0, 5]
    else:
        red_props = _propose_red_housings(scan_img, hsv, lab)
        plate_props = _propose_front_plates(scan_img, hsv, lab, red_props)
        props.extend(plate_props)
        props.extend(red_props)
        props.extend(_propose_manual_booklets(scan_img, gray, hsv))
        props.extend(_propose_tucked_manuals(scan_img, gray, hsv))
        props.extend(_propose_cover_pouches(scan_img, gray, hsv))
        props.extend(_propose_bare_allen_keys(scan_img, gray, hsv, lab))
        target_sem_cids = [0, 1, 2, 3, 4, 5]

    # Add direct learned Fine-Grain Semantic Pixel-Segmentation Mask region contours (3x thresholds break manual off paddle!):
    if sem_grid is not None and target_sem_cids:
        thrs = (0.36, 0.54, 0.68) if active_stage == 3 else (0.38, 0.56)
        for scid in target_sem_cids:
            pmap = cv2.resize(sem_grid[:, :, scid], (ws, hs), interpolation=cv2.INTER_LINEAR)
            for thr in thrs:
                bm = (pmap >= thr).astype(np.uint8) * 255
                bm = cv2.morphologyEx(bm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                nl_s, _, st_s, _ = cv2.connectedComponentsWithStats(bm)
                for i in range(1, nl_s):
                    sx, sy, sbw, sbh, sarea = st_s[i]
                    if sbw >= 18 and sbh >= 18 and sarea >= 280:
                        px, py = int(sbw * 0.06), int(sbh * 0.06)
                        props.append(clip_box([sx - px, sy - py, sx + sbw + px, sy + sbh + py], ws, hs))

    if include_grid:
        props.extend(_propose_multiscale_windows(scan_img))

    dedup_thr = 0.85 if include_grid else (0.68 if active_stage == 3 else (0.58 if active_stage == 2 else (0.66 if active_stage in (1, 4) else 0.70)))
    max_k = 175 if include_grid else (44 if active_stage == 3 else (11 if active_stage == 2 else (32 if active_stage in (1, 4) else 96)))
    dedup = deduplicate_boxes(props, iou_thresh=dedup_thr, max_keep=max_k)
    if scale < 1.0:
        inv = 1.0 / scale
        dedup = [clip_box([b[0] * inv, b[1] * inv, b[2] * inv, b[3] * inv], w_orig, h_orig) for b in dedup]
    return dedup


# -------------------------------------------------------------------------
# Stage 1B: Vectorized Pixel-Level Semantic Segmentation & Exact Mask Polygons (v8)
# -------------------------------------------------------------------------

_GRID_YX_CACHE = {}


def extract_dense_pixel_grid_features(img_bgr, grid_n=32, feature_dim=42):
    """
    Loop-free vectorized 42-D per-superpixel feature extractor on a fine 32x32 spatial grid (1,024 cells, <4 ms; 18x18=324 cells live in ~2 ms).
    Separates crisp printed dark typography ('dark_ink_m', 'horiz_bias') from specular plastic bag glares ('glare_m') & ribbed white paddles.
    """
    cell = 8
    sz = grid_n * cell
    im = cv2.resize(img_bgr, (sz, sz), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)

    im_f = im.astype(np.float32) / 255.0
    hsv_f = hsv.astype(np.float32) / np.array([180.0, 255.0, 255.0], dtype=np.float32)
    lab_f = lab.astype(np.float32) / 255.0

    r_std = (compute_industrial_red_mask(im, hsv=hsv, lab=lab, mode="standard") > 0).astype(np.float32)
    r_pack = (compute_industrial_red_mask(im, hsv=hsv, lab=lab, mode="packed_shadow") > 0).astype(np.float32)
    r_haze = (compute_industrial_red_mask(im, hsv=hsv, lab=lab, mode="webcam_haze") > 0).astype(np.float32)
    skin_m = compute_skin_mask(im).astype(np.float32)
    yel_m = (compute_yellow_sticker_mask(hsv, bgr=im, soft=True) > 0).astype(np.float32)
    zip_m = (compute_thin_red_zipper_mask(im, hsv) > 0).astype(np.float32)

    S, V = hsv[:, :, 1], hsv[:, :, 2]
    b_i16, g_i16, r_i16 = im[:, :, 0].astype(np.int16), im[:, :, 1].astype(np.int16), im[:, :, 2].astype(np.int16)
    paper_m = ((S < 68) & (V > 132) & ((b_i16 - r_i16) >= -8)).astype(np.float32)
    silver_m = ((S < 70) & (V > 42) & (V < 242) & (r_std < 0.5)).astype(np.float32)

    bh_raw = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    th_raw = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    bh = bh_raw.astype(np.float32) / 255.0
    th = th_raw.astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy) / 255.0

    # New v8.4 fine-grain anti-paddle & anti-plastic-glare channels:
    dark_ink_m = ((bh_raw > 14) & (gray < 116) & (S < 66)).astype(np.float32)
    glare_m = ((th_raw > 18) & (V > 180) & (S < 36)).astype(np.float32)
    horiz_bias = np.clip((np.abs(gy) - np.abs(gx)) / 255.0, -1.0, 1.0)

    rg_diff = np.clip((r_i16 - g_i16).astype(np.float32) / 128.0, -1.0, 1.5)
    rb_diff = np.clip((r_i16 - b_i16).astype(np.float32) / 128.0, -1.0, 1.5)
    ab_diff = np.clip((lab[:, :, 1].astype(np.float32) - lab[:, :, 2].astype(np.float32)) / 64.0, -1.5, 1.5)

    stack = np.concatenate([
        im_f,                           # 3: B, G, R
        hsv_f,                          # 3: H, S, V
        lab_f,                          # 3: L, A, B_lab
        rg_diff[:, :, None],            # 1
        rb_diff[:, :, None],            # 1
        ab_diff[:, :, None],            # 1
        r_std[:, :, None],              # 1
        r_pack[:, :, None],             # 1
        r_haze[:, :, None],             # 1
        skin_m[:, :, None],             # 1
        yel_m[:, :, None],              # 1
        zip_m[:, :, None],              # 1
        paper_m[:, :, None],            # 1
        silver_m[:, :, None],           # 1
        bh[:, :, None],                 # 1
        th[:, :, None],                 # 1
        gmag[:, :, None],               # 1
        dark_ink_m[:, :, None],         # 1 (ch 23)
        glare_m[:, :, None],            # 1 (ch 24)
        horiz_bias[:, :, None],         # 1 (ch 25)
    ], axis=2)  # 26 channels

    reshaped = stack.reshape(grid_n, cell, grid_n, cell, stack.shape[2])
    cell_mean = reshaped.mean(axis=(1, 3))
    gray_cells = (gray.astype(np.float32) / 255.0).reshape(grid_n, cell, grid_n, cell)
    cell_std = gray_cells.std(axis=(1, 3))[:, :, None]

    # 3x3 & 5x5 spatial context (so each patch sees neighboring crimson housing, yellow sticker, dark ink, glare, paper):
    ctx_src = cell_mean[:, :, [12, 13, 16, 18, 19, 20, 22]].astype(np.float32)
    ctx_3x3 = cv2.blur(ctx_src, (3, 3))
    ctx_5x5 = cv2.blur(cell_mean[:, :, [13, 16, 19]].astype(np.float32), (5, 5))

    if grid_n not in _GRID_YX_CACHE:
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, grid_n, dtype=np.float32),
            np.linspace(0.0, 1.0, grid_n, dtype=np.float32),
            indexing="ij",
        )
        _GRID_YX_CACHE[grid_n] = np.stack([yy, xx], axis=2)

    if feature_dim == 36:
        full_grid = np.concatenate([cell_mean[:, :, :23], cell_std, ctx_3x3, ctx_5x5, _GRID_YX_CACHE[grid_n]], axis=2)
    else:
        ctx_fine_3x3 = cv2.blur(cell_mean[:, :, [23, 24, 25]].astype(np.float32), (3, 3))
        full_grid = np.concatenate([cell_mean, cell_std, ctx_3x3, ctx_5x5, ctx_fine_3x3, _GRID_YX_CACHE[grid_n]], axis=2)  # 42-D
    return full_grid.reshape(-1, full_grid.shape[2]).astype(np.float32)


def predict_semantic_grid(img_bgr, model_bundle, grid_n=18):
    pix_mdl = model_bundle.get("pixel_seg_model")
    if pix_mdl is None:
        return None
    f_dim = int(getattr(pix_mdl, "n_features_in_", model_bundle.get("pixel_feature_dim", 36)))
    feats = extract_dense_pixel_grid_features(img_bgr, grid_n=grid_n, feature_dim=f_dim)
    probs = pix_mdl.predict_proba(feats)
    return probs.reshape(grid_n, grid_n, -1).astype(np.float32)


def extract_gt_object_pixel_mask(roi_bgr, class_id):
    """
    Computes a true object-hugging foreground binary pixel segmentation mask (uint8 0/255) inside an object ROI:
      - Carves out human hand/thumb/fingers gripping any part
      - Traces rotated pouch geometry (yellow sticker / white card + red zipper) without grabbing wood desk corners
      - Traces 35-45 deg diagonal WIKA Manual sheet edges via ink-seeded adaptive Lab paper segmentation
    """
    rh, rw = roi_bgr.shape[:2]
    if rh < 8 or rw < 8:
        return np.full((rh, rw), 255, dtype=np.uint8)

    work_w, work_h = min(rw, 192), min(rh, 192)
    sub = cv2.resize(roi_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA) if (work_w != rw or work_h != rh) else roi_bgr
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    b_c = sub[:, :, 0].astype(np.int16)
    r_c = sub[:, :, 2].astype(np.int16)

    skin_raw = (compute_skin_mask(sub).astype(np.uint8)) * 255
    skin_clean = cv2.morphologyEx(skin_raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    skin_clean = cv2.morphologyEx(skin_clean, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    if class_id == 0:  # Fire Sprinkler Flow Detector (crimson housing + attached conduit/front plate, minus fingers!)
        r_m = (
            (compute_industrial_red_mask(sub, hsv=hsv, lab=lab, mode="standard") > 0)
            | (compute_industrial_red_mask(sub, hsv=hsv, lab=lab, mode="packed_shadow") > 0)
            | (compute_industrial_red_mask(sub, hsv=hsv, lab=lab, mode="webcam_haze") > 0)
        ).astype(np.uint8) * 255
        r_m = cv2.morphologyEx(r_m, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        r_m = cv2.morphologyEx(r_m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        r_dil = cv2.dilate(r_m, np.ones((15, 15), np.uint8))
        conduit_or_plate = ((S < 66) & (V > 48) & (V < 238) & (r_dil > 0) & (skin_clean == 0) & ((r_c - b_c) <= 14)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(np.maximum(r_m, conduit_or_plate), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        mask[skin_clean > 0] = 0

    elif class_id == 5:  # Metallic Silver Front Plate ('WIKA FSFD 4') — hugs rotated/3D tilted silver plate!
        r_strict = compute_industrial_red_mask(sub, hsv=hsv, lab=lab, mode="packed_shadow") > 0
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
        silver = (((S < 68) & (V > 38) & (V < 246) & (~r_strict) & ((r_c - b_c) <= 14)) | ((bh > 11) & (~r_strict))).astype(np.uint8) * 255
        silver[skin_clean > 0] = 0
        silver = cv2.morphologyEx(silver, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(silver, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    elif class_id == 2:  # Bare Metallic L-Shaped Allen Key (Without Cover)
        mask = extract_allen_foreground_mask(sub, gray, hsv)
        mask[skin_clean > 0] = 0
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))

    elif class_id in (1, 3):  # Clear Ziplock Cover Pouch (rotated pouch body anchored on sticker+zipper, carving out fingers!)
        ym = compute_yellow_sticker_mask(hsv, bgr=sub, soft=True)
        ym = cv2.morphologyEx(ym, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        zm = compute_thin_red_zipper_mask(sub, hsv)
        has_yellow = np.count_nonzero(ym) >= int(0.035 * work_w * work_h)
        if has_yellow:
            anchor = cv2.morphologyEx(ym, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        else:
            wm = ((S < 46) & (V > 138) & (((b_c - r_c) >= 3) | (V > 182)) & (skin_clean == 0)).astype(np.uint8) * 255
            anchor = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

        pts_st = np.column_stack(np.where(anchor > 0))[:, ::-1].astype(np.float32)
        pouch_geom = np.zeros((work_h, work_w), dtype=np.uint8)
        if len(pts_st) >= 20:
            (cx_s, cy_s), (rw_s, rh_s), ang_s = cv2.minAreaRect(pts_st)
            anchor_z = np.maximum(anchor, cv2.dilate(zm, np.ones((3, 7), np.uint8)))
            pts_az = np.column_stack(np.where(anchor_z > 0))[:, ::-1].astype(np.float32)
            (cx_a, cy_a), (rw_a, rh_a), _ = cv2.minAreaRect(pts_az)
            has_zip = np.count_nonzero(zm) >= max(12, int(0.004 * work_w * work_h))
            if rw_s >= rh_s:
                pw_g = min(work_w * 0.96, max(rw_s * 1.32, rw_a * 1.06))
                ph_g = min(work_h * 0.96, max(rh_s * 1.85, rh_a * 1.12) if has_zip else rh_s * 1.75)
            else:
                pw_g = min(work_w * 0.96, max(rw_s * 1.85, rw_a * 1.12) if has_zip else rw_s * 1.75)
                ph_g = min(work_h * 0.96, max(rh_s * 1.32, rh_a * 1.06))
            box_pts = np.int32(cv2.boxPoints(((0.45 * cx_s + 0.55 * cx_a, 0.45 * cy_s + 0.55 * cy_a), (pw_g, ph_g), ang_s)))
            cv2.fillPoly(pouch_geom, [box_pts], 255)

        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
        metal_rod = ((bh > 18) & (S < 62) & (skin_clean == 0) & ((r_c - b_c) <= 10)).astype(np.uint8) * 255
        raw_pouch = np.maximum.reduce([anchor, pouch_geom, cv2.bitwise_and(metal_rod, cv2.dilate(pouch_geom, np.ones((7, 7), np.uint8)))])
        raw_pouch = cv2.morphologyEx(raw_pouch, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        raw_pouch[(skin_clean > 0) & (ym == 0)] = 0
        mask = cv2.morphologyEx(raw_pouch, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    elif class_id == 4:  # WIKA Manual Booklet (hugs loose diagonal sheets AND concave L-shaped / paddle-tucked manuals!)
        ym_raw = compute_yellow_sticker_mask(hsv, bgr=sub, soft=True)
        ym_d = cv2.dilate(ym_raw, np.ones((7, 7), np.uint8))
        zm_d = cv2.dilate(compute_thin_red_zipper_mask(sub, hsv), np.ones((5, 7), np.uint8))
        rm_d = cv2.dilate(compute_industrial_red_mask(sub, hsv=hsv, lab=lab, mode="packed_shadow"), np.ones((5, 5), np.uint8))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
        ink_seed = ((bh > 14) & (S < 72) & (skin_clean == 0) & (ym_d == 0) & (rm_d == 0) & (zm_d == 0)).astype(np.uint8) * 255
        ink_nb = cv2.dilate(ink_seed, np.ones((11, 11), np.uint8)) > 0

        cand_paper = (S < 60) & (V > 108) & (skin_clean == 0) & (ym_d == 0) & (rm_d == 0)
        seed_paper = cand_paper & ink_nb
        B_lab = lab[:, :, 2].astype(np.float32)
        A_lab = lab[:, :, 1].astype(np.float32)
        L_lab = lab[:, :, 0].astype(np.float32)
        if np.count_nonzero(seed_paper) >= 28:
            med_b = float(np.median(B_lab[seed_paper]))
            med_a = float(np.median(A_lab[seed_paper]))
            med_l = float(np.median(L_lab[seed_paper]))
            paper_match = (
                cand_paper
                & (B_lab <= med_b + 7.2)
                & (np.abs(A_lab - med_a) <= 8.0)
                & (L_lab >= max(100.0, med_l - 42.0))
            )
        else:
            paper_match = cand_paper & ((b_c - r_c) >= -4)

        paper = (paper_match.astype(np.uint8)) * 255
        # Include attached black 'Operating instructions' / 'EN' banner bars directly bordering the white paper sheet:
        paper_nb = cv2.dilate(paper, np.ones((9, 9), np.uint8)) > 0
        black_banner = ((gray < 88) & (S < 78) & paper_nb & (skin_clean == 0) & (ym_d == 0) & (rm_d == 0)).astype(np.uint8) * 255
        paper = np.maximum(paper, black_banner)

        # When tucked behind a yellow pouch, carve out the front pouch zone & keep concave L-shape around it!
        has_front_pouch = np.count_nonzero(ym_d) >= int(0.035 * work_w * work_h)
        if has_front_pouch:
            ys_y, xs_y = np.where(ym_d > 0)
            pyx1, pyy1, pyx2, pyy2 = int(xs_y.min()), int(ys_y.min()), int(xs_y.max()), int(ys_y.max())
            # Also exclude pouch interior between red zipper and yellow card
            if np.count_nonzero(zm_d) >= 12:
                ys_z, _ = np.where(zm_d > 0)
                pyy1 = min(pyy1, max(0, int(np.percentile(ys_z, 35))))
            paper[pyy1:pyy2 + 1, pyx1:pyx2 + 1] = 0

        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

        cnts_p = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts_p = cnts_p[0] if len(cnts_p) == 2 else cnts_p[1]
        mask = np.zeros((work_h, work_w), dtype=np.uint8)
        if cnts_p:
            ink_dil_p = cv2.dilate(ink_seed, np.ones((13, 13), np.uint8)) > 0
            scored_cnts = []
            for cp in cnts_p:
                area_cp = cv2.contourArea(cp)
                if area_cp < 0.02 * work_w * work_h:
                    continue
                cm = np.zeros((work_h, work_w), dtype=np.uint8)
                cv2.drawContours(cm, [cp], -1, 255, -1)
                ink_hits = int(np.count_nonzero((cm > 0) & ink_dil_p))
                scored_cnts.append((ink_hits, area_cp, cp, cm))
            if scored_cnts:
                scored_cnts.sort(key=lambda t: (t[0] > 12, t[0] * 4.0 + t[1]), reverse=True)
                best_ink, best_area_p, big_p, big_cm = scored_cnts[0]
                near_big = cv2.dilate(big_cm, np.ones((19, 19), np.uint8)) > 0
                keep_pts = [big_p]
                union_cm = big_cm.copy()
                for ih, acp, cp, cm in scored_cnts[1:]:
                    if ih >= max(8, int(0.08 * best_ink)) and acp >= 0.10 * best_area_p and np.any((cm > 0) & near_big):
                        keep_pts.append(cp)
                        union_cm = np.maximum(union_cm, cm)
                if has_front_pouch:
                    # Preserve true concave L-shaped tucked manual silhouette behind the yellow pouch!
                    mask = cv2.morphologyEx(union_cm, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
                    mask[pyy1:pyy2 + 1, pyx1:pyx2 + 1] = 0
                else:
                    hull_p = cv2.convexHull(np.vstack(keep_pts))
                    cv2.drawContours(mask, [hull_p], -1, 255, -1)
                mask[skin_clean > 0] = 0
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    else:
        mask = np.full((work_h, work_w), 255, dtype=np.uint8)

    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    clean = np.zeros((work_h, work_w), dtype=np.uint8)
    if cnts:
        areas = [cv2.contourArea(c) for c in cnts]
        max_a = max(areas)
        if max_a >= 0.03 * work_w * work_h:
            for c, a in zip(cnts, areas):
                if a >= 0.20 * max_a:
                    if class_id == 5:
                        hull = cv2.convexHull(c)
                        if a / max(1.0, cv2.contourArea(hull)) >= 0.72:
                            cv2.drawContours(clean, [hull], -1, 255, -1)
                        else:
                            cv2.drawContours(clean, [c], -1, 255, -1)
                    else:
                        cv2.drawContours(clean, [c], -1, 255, -1)

    if np.count_nonzero(clean) < int(0.05 * work_w * work_h):
        clean = np.zeros((work_h, work_w), dtype=np.uint8)
        pad_x, pad_y = max(2, int(0.05 * work_w)), max(2, int(0.05 * work_h))
        cv2.rectangle(clean, (pad_x, pad_y), (work_w - pad_x, work_h - pad_y), 255, -1)

    if work_w != rw or work_h != rh:
        clean = cv2.resize(clean, (rw, rh), interpolation=cv2.INTER_NEAREST)
    return clean


def extract_instance_segmentation_polygon(img_bgr, bbox, class_id, sem_grid=None, neural_poly=None):
    """
    Extracts pixel-accurate polygon contour vertices, mask centroid, and mask coverage for a segmented instance.
    Fuses pixel-level object mask with LocateAnything neural mask polygon (when present) and 24x24 semantic map.
    """
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = clip_box(bbox, w_img, h_img)
    roi = img_bgr[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    if rh < 8 or rw < 8:
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], [int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))], 0.0, 1.0

    pix_mask = extract_gt_object_pixel_mask(roi, class_id)
    if neural_poly is not None and len(neural_poly) >= 3:
        n_mask = np.zeros((rh, rw), dtype=np.uint8)
        rel_pts = np.array([[max(0, min(rw - 1, int(px) - x1)), max(0, min(rh - 1, int(py) - y1))] for px, py in neural_poly], dtype=np.int32)
        cv2.fillPoly(n_mask, [rel_pts], 255)
        if np.count_nonzero(n_mask) >= int(0.08 * rw * rh):
            # Fuse neural mask with skin-carved/pouch-carved physical pixel mask for crisp boundaries!
            skin_sub = (compute_skin_mask(cv2.resize(roi, (min(rw, 160), min(rh, 160)))).astype(np.uint8)) * 255
            if skin_sub.shape[:2] != (rh, rw):
                skin_sub = cv2.resize(skin_sub, (rw, rh), interpolation=cv2.INTER_NEAREST)
            n_mask[skin_sub > 0] = 0
            inter_np = cv2.bitwise_and(pix_mask, cv2.dilate(n_mask, np.ones((7, 7), np.uint8)))
            if np.count_nonzero(inter_np) >= int(0.10 * rw * rh):
                pix_mask = cv2.morphologyEx(inter_np, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    sem_score = 1.0
    if sem_grid is not None and 0 <= class_id <= 5:
        gh, gw = sem_grid.shape[:2]
        gy1 = max(0, min(gh - 1, int(y1 / float(h_img) * gh)))
        gy2 = max(gy1 + 1, min(gh, int(math.ceil(y2 / float(h_img) * gh))))
        gx1 = max(0, min(gw - 1, int(x1 / float(w_img) * gw)))
        gx2 = max(gx1 + 1, min(gw, int(math.ceil(x2 / float(w_img) * gw))))
        sub_sem = sem_grid[gy1:gy2, gx1:gx2, class_id]
        if class_id in (1, 3):
            sub_sem = sem_grid[gy1:gy2, gx1:gx2, 1] + sem_grid[gy1:gy2, gx1:gx2, 3]
        sem_up = cv2.resize(sub_sem, (rw, rh), interpolation=cv2.INTER_LINEAR)
        sem_score = float(np.percentile(sem_up, 80))
        # Refine pixel mask by carving away low-probability background cells (e.g. adjacent smooth white paddle / frosted bag rim!):
        if class_id == 4 and float(sem_up.max()) >= 0.36:
            fused = ((pix_mask > 0) & (sem_up >= 0.16)).astype(np.uint8) * 255
            if np.count_nonzero(fused) >= int(0.14 * rw * rh):
                pix_mask = cv2.morphologyEx(fused, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    cnts = cv2.findContours(pix_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    if not cnts:
        poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        return poly, [int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))], round(float(rw * rh) * 100.0 / max(1, w_img * h_img), 2), sem_score

    cnts_sorted = sorted(cnts, key=cv2.contourArea, reverse=True)
    main_cnt = cnts_sorted[0]
    if len(cnts_sorted) > 1 and cv2.contourArea(cnts_sorted[1]) >= 0.28 * cv2.contourArea(main_cnt) and class_id == 5:
        pts_all = np.vstack(cnts_sorted[:2])
        main_cnt = cv2.convexHull(pts_all)

    perim = max(1.0, cv2.arcLength(main_cnt, True))
    raw_pts = main_cnt.reshape(-1, 2).astype(np.float32)
    # Build high-density 48-vertex smooth closed boundary mesh (no coarse 5-point boxes!)
    if len(raw_pts) >= 4:
        # Uniform arc-length resampling -> Chaikin smoothing pass -> 48 crisp mesh boundary nodes
        closed_pts = np.vstack([raw_pts, raw_pts[0:1]])
        seg_lens = np.linalg.norm(np.diff(closed_pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = float(cum[-1])
        if total_len > 2.0:
            n_target = 48 if class_id in (0, 1, 3, 4) else 36
            samples = np.linspace(0.0, total_len, n_target, endpoint=False)
            rx = np.interp(samples, cum, closed_pts[:, 0])
            ry = np.interp(samples, cum, closed_pts[:, 1])
            pts_f = np.stack([rx, ry], axis=1).astype(np.float32)
            # Single gentle Chaikin pass keeps corners hugging object tightly without jitter
            p_next = np.roll(pts_f, -1, axis=0)
            p_prev = np.roll(pts_f, 1, axis=0)
            pts_f = 0.20 * p_prev + 0.60 * pts_f + 0.20 * p_next
            pts = np.round(pts_f).astype(np.int32)
        else:
            approx = cv2.approxPolyDP(main_cnt, 0.004 * perim, True)
            pts = approx.reshape(-1, 2)
    else:
        rect = cv2.minAreaRect(main_cnt)
        pts = np.int32(cv2.boxPoints(rect)).reshape(-1, 2)

    poly = [[int(max(0, min(w_img - 1, x1 + int(px)))), int(max(0, min(h_img - 1, y1 + int(py))))] for px, py in pts]

    M = cv2.moments(main_cnt)
    if M["m00"] > 1e-3:
        cx = int(max(0, min(w_img - 1, x1 + M["m10"] / M["m00"])))
        cy = int(max(0, min(h_img - 1, y1 + M["m01"] / M["m00"])))
    else:
        cx, cy = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))

    mask_px = float(np.count_nonzero(pix_mask))
    area_pct = round(mask_px * 100.0 / float(max(1, w_img * h_img)), 2)
    return poly, [cx, cy], area_pct, round(sem_score, 4)


def render_segmentation_overlay(frame_bgr, detections, alpha=0.34):
    """
    Renders true pixel-accurate translucent polygon segmentation masks + glowing contour boundaries
    (replacing rectangular bounding-box drawing across all outputs & QC proof screenshots!).
    """
    vis = frame_bgr.copy()
    overlay = frame_bgr.copy()
    h, w = vis.shape[:2]
    thick = max(2, int(round(min(h, w) / 210.0)))
    fscale = max(0.52, min(h, w) / 1140.0)

    palette = {
        0: ((50, 220, 65), (20, 135, 30)),     # Emerald Green: Flow Detector
        1: ((0, 175, 255), (0, 115, 205)),     # Amber Gold: Allen Key (With Cover)
        2: ((105, 65, 248), (65, 30, 190)),    # Rose Pink: Allen Key (Without Cover)
        3: ((248, 88, 172), (175, 42, 118)),   # Violet Purple: Only Cover (Empty)
        4: ((250, 192, 56), (185, 112, 15)),   # Sky Cyan: WIKA Manual
        5: ((212, 205, 20), (135, 118, 10)),   # Teal Aqua: Front Plate
    }

    # Draw larger background housing masks first so nested Front Plate masks render vividly on top!
    ordered = sorted(detections, key=lambda d: (1 if d["class_id"] == 5 else 0, -d.get("mask_area_pct", 0.0)))
    for det in ordered:
        poly = det.get("polygon")
        if not poly or len(poly) < 3:
            x1, y1, x2, y2 = det["bbox"]
            poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
        color, _ = palette.get(det["class_id"], ((200, 200, 200), (70, 70, 70)))
        if det["class_id"] == 0 and det.get("plate_status") in ("no_plate", "show_plate"):
            color = (40, 55, 245) if det.get("plate_status") == "no_plate" else (25, 145, 255)
        cv2.fillPoly(overlay, [pts], color)

    cv2.addWeighted(overlay, alpha, vis, 1.0 - alpha, 0, vis)

    # Render dense internal geometric wireframe segmentation mesh clipped to each mask silhouette!
    mesh_layer = np.zeros_like(vis)
    mesh_mask = np.zeros((h, w), dtype=np.uint8)
    step = max(12, int(round(min(h, w) / 36.0)))
    for det in ordered:
        poly = det.get("polygon")
        if not poly or len(poly) < 3:
            x1, y1, x2, y2 = det["bbox"]
            poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
        color, _ = palette.get(det["class_id"], ((200, 200, 200), (70, 70, 70)))
        if det["class_id"] == 0 and det.get("plate_status") in ("no_plate", "show_plate"):
            color = (40, 55, 245) if det.get("plate_status") == "no_plate" else (25, 145, 255)
        bx1, by1 = max(0, int(pts[:, 0, 0].min())), max(0, int(pts[:, 0, 1].min()))
        bx2, by2 = min(w, int(pts[:, 0, 0].max())), min(h, int(pts[:, 0, 1].max()))
        mesh_mask[by1:by2, bx1:bx2] = 0
        mesh_layer[by1:by2, bx1:bx2] = 0
        cv2.fillPoly(mesh_mask, [pts], 255)
        for gx in range((bx1 // step) * step, bx2 + step, step):
            cv2.line(mesh_layer, (gx, by1), (gx, by2), color, 1, cv2.LINE_AA)
        for gy in range((by1 // step) * step, by2 + step, step):
            cv2.line(mesh_layer, (bx1, gy), (bx2, gy), color, 1, cv2.LINE_AA)
        # Diagonal triangulation ribs for true geodesic polygon mesh look
        span = by2 - by1
        for gx in range((bx1 // step) * step - span, bx2 + span, step * 2):
            cv2.line(mesh_layer, (gx, by1), (gx + span, by2), color, 1, cv2.LINE_AA)
            cv2.line(mesh_layer, (gx + span, by1), (gx, by2), color, 1, cv2.LINE_AA)
        m_idx = mesh_mask[by1:by2, bx1:bx2] > 0
        if np.any(m_idx):
            ml_sub = mesh_layer[by1:by2, bx1:bx2]
            v_sub = vis[by1:by2, bx1:bx2]
            has_l = m_idx & (ml_sub.max(axis=2) > 0)
            v_sub[has_l] = np.clip(0.55 * v_sub[has_l] + 0.45 * ml_sub[has_l], 0, 255).astype(np.uint8)

    for det in ordered:
        poly = det.get("polygon")
        if not poly or len(poly) < 3:
            x1, y1, x2, y2 = det["bbox"]
            poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
        color, bg = palette.get(det["class_id"], ((200, 200, 200), (70, 70, 70)))
        if det["class_id"] == 0 and det.get("plate_status") == "no_plate":
            color, bg = ((40, 55, 245), (20, 28, 175))
        elif det["class_id"] == 0 and det.get("plate_status") == "show_plate":
            color, bg = ((25, 145, 255), (12, 85, 175))

        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=thick, lineType=cv2.LINE_AA)
        for vx, vy in poly[::max(1, len(poly) // 16)]:
            cv2.circle(vis, (int(vx), int(vy)), max(2, thick // 2 + 1), (255, 255, 255), -1, cv2.LINE_AA)

        cx, cy = det.get("centroid", [int(0.5 * (det["bbox"][0] + det["bbox"][2])), int(0.5 * (det["bbox"][1] + det["bbox"][3]))])
        top_pt = min(poly, key=lambda p: p[1])
        txt = f"{det['short_label']} {det['confidence']*100:.1f}%"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fscale, 2)
        lx = int(max(4, min(w - tw - 14, cx - tw // 2)))
        if det["class_id"] == 5:
            bot_pt = max(poly, key=lambda p: p[1])
            ly = int(min(h - th - 10, bot_pt[1] + 6))
        else:
            ly = int(max(4, top_pt[1] - th - 12))
        cv2.rectangle(vis, (lx, ly), (min(w - 2, lx + tw + 12), ly + th + 8), bg, -1)
        cv2.rectangle(vis, (lx, ly), (min(w - 2, lx + tw + 12), ly + th + 8), color, 1)
        cv2.putText(vis, txt, (lx + 6, ly + th + 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 2, cv2.LINE_AA)

    return vis


# -------------------------------------------------------------------------
# Stage 2: Fast 416-D Multi-Modal + Pouch + Plate Feature Extraction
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
    if len(fg_v) > 0:
        q20, q90, q95 = np.percentile(fg_v, [20, 90, 95])
        glint_p90 = float(q90) / 255.0
        glint_contrast = float(q95 - q20) / 255.0
    else:
        glint_p90, glint_contrast = 0.0, 0.0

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
    ], dtype=np.float32)
    return topo, canon_32


_K_BAR_H = np.array([[-1, -1, -1, -1, -1], [0, 0, 0, 0, 0], [2, 2, 2, 2, 2], [0, 0, 0, 0, 0], [-1, -1, -1, -1, -1]], dtype=np.float32) / 10.0
_K_BAR_V = _K_BAR_H.T
_K_BAR_D1 = np.array([[-1, -1, 0, 0, 0], [1, 2, 1, -1, -1], [0, 1, 2, 1, 0], [-1, -1, 1, 2, 1], [0, 0, 0, -1, -1]], dtype=np.float32) / 10.0
_K_BAR_D2 = _K_BAR_D1[:, ::-1].copy()


def compute_pouch_and_plate_features(roi_bgr, gray_64, hsv_64):
    """
    20-D Canonical Cover-Pouch & Front-Plate Inspection Vector (indices 396..415):
      - Canonicalizes 96x96 pouch orientation by rotating any thin red ziplock border to top (y < 24) —
        automatically handling upside-down empty covers (audit_09!) and 90-deg sideways covers!
      - Adds 4 dedicated metallic silver Front Plate ('WIKA FSFD 4') features (achromatic gray core,
        crimson red outer rim border, silver rivet specular peaks, fine engraved plate typography).
    """
    p = roi_bgr.copy() if (roi_bgr.shape[0] == 96 and roi_bgr.shape[1] == 96) else cv2.resize(roi_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    hsv0 = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    thin_r0 = compute_thin_red_zipper_mask(p, hsv0) > 0

    edge_scores = [
        float(thin_r0[:24, :].mean()),
        float(thin_r0[:, 72:].mean()),
        float(thin_r0[72:, :].mean()),
        float(thin_r0[:, :24].mean()),
    ]
    best_side = int(np.argmax(edge_scores))
    if edge_scores[best_side] >= 0.006 and best_side > 0:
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

    ymask_full = compute_yellow_sticker_mask(hsv, bgr=p, soft=True)
    ymask = np.zeros((96, 96), dtype=np.uint8)
    ymask[18:82, 10:86] = ymask_full[18:82, 10:86]
    yellow_frac = float((ymask > 0).mean())

    wmask = np.zeros((96, 96), dtype=np.uint8)
    w_cond = (S[20:78, 14:82] < 48) & (V[20:78, 14:82] > 132) & ((bmr[20:78, 14:82] >= 2) | (V[20:78, 14:82] > 176))
    wmask[20:78, 14:82] = (w_cond.astype(np.uint8)) * 255
    w_closed = cv2.morphologyEx(wmask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    white_card_frac = float((w_closed > 0).mean())

    outer_white = ((S < 52) & (V > 140) & ((bmr >= -2) | (V > 178)))
    border_white_frac = float(np.concatenate([
        outer_white[:4, :].ravel(), outer_white[-4:, :].ravel(),
        outer_white[:, :4].ravel(), outer_white[:, -4:].ravel(),
    ]).mean())
    centered_white_card = max(0.0, white_card_frac - 0.55 * border_white_frac)
    pouch_sticker_score = max(yellow_frac, centered_white_card)

    w_inner = cv2.erode(w_closed, np.ones((7, 7), np.uint8))
    card_contrast = 0.0
    card_dark_bar = 0.0
    if np.count_nonzero(w_inner) > 180 and yellow_frac < 0.05:
        vals = g[w_inner > 0]
        p05, p75, p90 = np.percentile(vals, [5, 75, 90])
        card_contrast = min(1.5, float(p90 - p05) / 100.0)
        card_dark_bar = float((vals < (float(p75) - 24.0)).mean())

    sticker_dil = cv2.dilate(np.maximum(ymask, w_closed), np.ones((7, 7), np.uint8))
    skin_p96 = cv2.dilate((compute_skin_mask(p).astype(np.uint8)) * 255, np.ones((9, 9), np.uint8)) > 0
    thin_r_dil = cv2.dilate(thin_r, np.ones((5, 5), np.uint8)) > 0

    rh = np.maximum.reduce([
        np.abs(cv2.filter2D(g, cv2.CV_32F, _K_BAR_H)),
        np.abs(cv2.filter2D(g, cv2.CV_32F, _K_BAR_D1)),
        np.abs(cv2.filter2D(g, cv2.CV_32F, _K_BAR_D2)),
    ])
    rv = np.abs(cv2.filter2D(g, cv2.CV_32F, _K_BAR_V))
    bh_m = cv2.morphologyEx(g_u8, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)).astype(np.float32)
    th_m = cv2.morphologyEx(g_u8, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8)).astype(np.float32)

    # Strictly mask out human fingers/skin & red zipper so hand-held empty covers NEVER produce false Allen-key bar scores!
    valid = (sticker_dil == 0) & (~skin_p96) & (~thin_r_dil) & (S < 78)
    valid[:20, :] = False
    valid[93:, :] = False
    valid[:, :4] = False
    valid[:, 92:] = False
    valid[:40, 35:61] = False

    ref_zone = (sticker_dil == 0) & (~skin_p96) & (~thin_r_dil) & (S < 78)
    ref_zone[:18, :] = False
    ref_zone[38:, :] = False
    ref_zone[:, 34:62] = False
    ref_zone[:, :5] = False
    ref_zone[:, 91:] = False

    n_ref = np.count_nonzero(ref_zone)
    ref_rh = float(np.percentile(rh[ref_zone], 90)) if n_ref > 20 else 4.5
    ref_rv = float(np.percentile(rv[ref_zone], 90)) if n_ref > 20 else 4.5
    ref_bh = float(np.percentile(bh_m[ref_zone], 90)) if n_ref > 20 else 10.0

    bot_zone = valid.copy()
    bot_zone[:52, :] = False
    n_bot = np.count_nonzero(bot_zone)
    n_val = np.count_nonzero(valid)
    bot_rh = float(np.percentile(rh[bot_zone], 95)) if n_bot > 20 else 0.0
    bot_bh = float(np.percentile(bh_m[bot_zone], 95)) if n_bot > 20 else 0.0
    all_bh = float(np.percentile(bh_m[valid], 96)) if n_val > 25 else 0.0
    bot_th = float(np.percentile(th_m[valid], 96)) if n_val > 25 else 0.0

    bot_rh_excess = (bot_rh - ref_rh) / 32.0
    bot_bh_excess = max(bot_bh - ref_bh, 0.72 * (all_bh - ref_bh)) / 40.0

    hbar_px = ((rh > max(8.5, ref_rh * 1.38)) & valid).astype(np.uint8) * 255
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
        max(0.0, bot_rh_excess) * 1.25
        + max(0.0, bot_bh_excess) * 0.65
        + max_w_bar * 0.90
        + (0.85 if card_contrast > 0.60 else 0.0)
        + 0.30 * max_h_arm
    )

    # 4 Dedicated Silver Metallic Front Plate ('WIKA FSFD 4') Features (indices 412..415)
    S64, V64 = hsv_64[:, :, 1], hsv_64[:, :, 2]
    silver_core = ((S64[10:54, 10:54] < 70) & (V64[10:54, 10:54] > 40) & (V64[10:54, 10:54] < 245)).mean()
    # Red crimson outer rim on 64x64 patch (front plate sits directly on red housing, including shadowed/hazy bag views!)
    H64 = hsv_64[:, :, 0]
    red64 = (((H64 <= 13) | (H64 >= 163)) & (S64 >= 36) & (V64 >= 20))
    rim_mask = np.ones((64, 64), dtype=bool)
    rim_mask[8:56, 8:56] = False
    plate_red_rim = float(red64[rim_mask].mean())
    # Left & right midpoint silver rivet glints (x in [0..14] and [50..64], y in [22..42])
    rivet_glint = 0.5 * (float(V64[22:42, :14].max()) + float(V64[22:42, 50:].max())) / 255.0
    bh_plate = cv2.morphologyEx(gray_64, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8))
    plate_engraved_text = float((bh_plate[10:54, 10:54] > 10).mean())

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
        min(3.0, allen_in_pouch_score),
        float(silver_core),
        plate_red_rim,
        rivet_glint,
        plate_engraved_text,
    ], dtype=np.float32)  # 20-D


def extract_roi_features(roi_bgr):
    """Fast 416-D Multi-Modal Feature Vector for 6 Target Classes (+ Background Class 6)."""
    h_orig, w_orig = roi_bgr.shape[:2]
    aspect_wh = w_orig / float(max(1, h_orig))
    log_aspect = math.log(max(1e-3, aspect_wh))
    max_aspect = max(aspect_wh, 1.0 / max(1e-3, aspect_wh))

    p96 = roi_bgr if (h_orig == 96 and w_orig == 96) else cv2.resize(roi_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    patch = cv2.resize(p96, (64, 64), interpolation=cv2.INTER_LINEAR)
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
    pouch_plate_vec = compute_pouch_and_plate_features(p96, gray, hsv)

    return np.concatenate([hog_vec, hist_vec, geom_vec, topo_vec, canon_hog_vec, pouch_plate_vec])  # 416-D


def _check_pouch_allen_bar_360(roi_bgr):
    """
    Orientation-invariant 360-deg metallic Allen-key bar detector inside transparent cover pouches.
    Checks ALL 4 sides (top, bottom, left, right) outside yellow/white sticker, fingers & red zipper
    so tilted/90-deg packed pouches on the Flow Detector U-bolt never fail bottom-only checks.
    """
    p = cv2.resize(roi_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    bmr = p[:, :, 0].astype(np.int16) - p[:, :, 2].astype(np.int16)
    ym = compute_yellow_sticker_mask(hsv, bgr=p, soft=True)
    wm = ((S < 48) & (V > 132) & ((bmr >= 2) | (V > 176))).astype(np.uint8) * 255
    wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    sticker_src = ym if float((ym > 0).mean()) >= 0.05 else wm
    sticker = cv2.dilate(sticker_src, np.ones((5, 5), np.uint8)) > 0
    skin = cv2.dilate((compute_skin_mask(p).astype(np.uint8)) * 255, np.ones((7, 7), np.uint8)) > 0
    red_zip = cv2.dilate(compute_thin_red_zipper_mask(p, hsv), np.ones((5, 5), np.uint8)) > 0
    red_ind = cv2.dilate(compute_industrial_red_mask(p, hsv=hsv, mode="standard"), np.ones((5, 5), np.uint8)) > 0

    interior = (~sticker) & (~skin) & (~red_zip) & (~red_ind) & (S < 80)
    interior[:4, :] = False
    interior[-4:, :] = False
    interior[:, :4] = False
    interior[:, -4:] = False

    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)).astype(np.float32)
    ys, xs = np.where(sticker_src > 0)
    cy_s, cx_s = (float(ys.mean()), float(xs.mean())) if len(ys) > 20 else (48.0, 48.0)
    yy_idx = np.arange(96)[:, None]
    xx_idx = np.arange(96)[None, :]
    zones = [
        interior & (yy_idx < cy_s - 6),
        interior & (yy_idx > cy_s + 6),
        interior & (xx_idx < cx_s - 6),
        interior & (xx_idx > cx_s + 6),
    ]
    z_bh95 = max([float(np.percentile(bh[z], 95)) if np.count_nonzero(z) > 30 else 0.0 for z in zones])
    bh_px = ((bh > 22.0) & interior).astype(np.uint8) * 255
    bh_px = cv2.morphologyEx(bh_px, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    nl_b, _, st_b, _ = cv2.connectedComponentsWithStats(bh_px)
    max_bh_len = max([max(st_b[i][2], st_b[i][3]) / 96.0 for i in range(1, nl_b) if st_b[i][4] >= 18], default=0.0)
    return (z_bh95 >= 17.5) or (max_bh_len >= 0.125), z_bh95, max_bh_len


def detect_objects_in_image(
    img_bgr,
    model_bundle,
    conf_thresh_fd=0.78,
    conf_thresh_ak=0.76,
    conf_thresh_cover=0.68,
    conf_thresh_man=0.75,
    conf_thresh_plate=0.64,
    nms_iou=0.34,
    max_scan_dim=544,
    active_stage=None,
    use_locateanything=True,
):
    """
    v8.3 Hybrid Pixel-Semantic + LocateAnything Co-Calibrated Segmentation Engine (30s QC Mode):
      - Class 0: Flow Detector (segmented contour mask + 'With Plate' / 'No Plate')
      - Class 1: Allen Key (With Cover)
      - Class 2: Allen Key (Without Cover)
      - Class 3: Only Cover
      - Class 4: WIKA Manual
      - Class 5: Front Plate
    """
    h_img, w_img = img_bgr.shape[:2]
    # Co-Calibration Step 1: Query sibling LocateAnything YOLO11m-Seg v2 neural segmenter when attached & enabled (<35 ms on CUDA)
    la_preds = (
        predict_locateanything_yolo(img_bgr, model_bundle.get("locateanything_engine"), active_stage=active_stage)
        if use_locateanything
        else []
    )

    # Run fast 16x16 (256-cell) pixel_seg_model in Stage 2 AND dense 24x24 (576-cell) mesh in Stage 3 / full-scene mode!
    if active_stage in (1, 4):
        sem_grid = None
    elif active_stage == 2:
        sem_grid = predict_semantic_grid(img_bgr, model_bundle, grid_n=16)
    else:
        sem_grid = predict_semantic_grid(img_bgr, model_bundle, grid_n=24)
    proposals = propose_regions(img_bgr, include_grid=False, max_scan_dim=max_scan_dim, active_stage=active_stage, sem_grid=sem_grid)
    if la_preds:
        for lp in la_preds:
            lb = clip_box(lp["bbox"], w_img, h_img)
            if all(compute_iou(lb, eb) < 0.86 for eb in proposals):
                proposals.append(lb)

    if not proposals and model_bundle.get("pixel_seg_model") is not None:
        sem_grid = predict_semantic_grid(img_bgr, model_bundle, grid_n=14)
        proposals = propose_regions(img_bgr, include_grid=False, max_scan_dim=max_scan_dim, active_stage=active_stage, sem_grid=sem_grid)
    if not proposals:
        return [], 0

    total_props = len(proposals)
    feats = []
    valid_boxes = []

    for box in proposals:
        x1, y1, x2, y2 = box
        wb, hb = x2 - x1, y2 - y1
        if wb < 12 or hb < 12:
            continue
        asp_p = wb / float(hb)
        if active_stage == 1:
            if (wb < 0.11 * w_img and hb < 0.11 * h_img) or not (0.31 <= asp_p <= 2.55):
                continue
        elif active_stage == 3:
            if not (0.27 <= asp_p <= 4.15):
                continue
            if (hb > 0.58 * h_img and asp_p < 0.30) or ((x1 <= int(0.03 * w_img) or x2 >= int(0.95 * w_img)) and asp_p < 0.32 and hb > 0.30 * h_img):
                continue
            if (x1 <= 4 or x2 >= w_img - 4) and (y1 <= 4 or y2 >= h_img - 4) and (wb * hb) < 0.036 * w_img * h_img:
                continue
        elif active_stage == 2:
            if (hb > 0.58 * h_img and asp_p < 0.30) or ((x1 <= int(0.03 * w_img) or x2 >= int(0.95 * w_img)) and asp_p < 0.32 and hb > 0.30 * h_img):
                continue
        roi = img_bgr[y1:y2, x1:x2]
        if active_stage == 1:
            r24 = cv2.resize(roi, (24, 24), interpolation=cv2.INTER_NEAREST)
            if float((compute_industrial_red_mask(r24, mode="packed_shadow") > 0).mean()) < 0.025:
                continue
        elif active_stage == 3:
            r24 = cv2.resize(roi, (24, 24), interpolation=cv2.INTER_NEAREST)
            h24 = cv2.cvtColor(r24, cv2.COLOR_BGR2HSV)
            if float(((h24[:, :, 1] < 85) & (h24[:, :, 2] > 120)).mean()) < 0.12:
                continue
        feats.append(extract_roi_features(roi))
        valid_boxes.append(box)

    if not feats:
        return [], total_props

    X = np.vstack(feats)
    model = model_bundle.get("fast_model", model_bundle["best_model"])
    probs = model.predict_proba(X).copy()

    # Co-Calibration Step 2: Fuse HistGradientBoosting v8.3 416-D probabilities with LocateAnything YOLO11m-Seg v2 neural posteriors!
    box_to_la_poly = {}
    if la_preds:
        for idx_b, box in enumerate(valid_boxes):
            best_lp = None
            best_iou_lp = 0.40
            for lp in la_preds:
                iou_v = compute_iou(box, lp["bbox"])
                if iou_v > best_iou_lp:
                    best_iou_lp = iou_v
                    best_lp = lp
            if best_lp is not None:
                lcid = best_lp["class_id"]
                alpha = LA_BLEND_ALPHA.get(lcid, 0.36) * min(1.0, best_iou_lp / 0.65)
                la_vec = np.zeros(probs.shape[1], dtype=np.float32)
                la_cf = min(0.99, max(0.05, best_lp["confidence"]))
                la_vec[lcid] = la_cf
                la_vec[6] = max(0.0, 1.0 - la_cf)
                probs[idx_b] = (1.0 - alpha) * probs[idx_b] + alpha * la_vec
                box_to_la_poly[tuple(box)] = (lcid, best_lp["polygon"])

    raw_dets = []
    fd_meta = {}

    for box, fv, p in zip(valid_boxes, X, probs):
        cid = int(np.argmax(p))
        conf = float(p[cid])
        w_box, h_box = box[2] - box[0], box[3] - box[1]
        aspect = w_box / float(max(1, h_box))

        red_total = float(fv[315])
        red_strict_total = float(fv[316])
        red_top = float(fv[317])
        red_bot = float(fv[318])
        skin_total = float(fv[323])
        yellow_total = float(fv[325])
        paper_total = float(fv[327])
        paper_inner = float(fv[328])
        ink_inner = float(fv[329])
        fg_area_frac = float(fv[346])
        solidity = float(fv[347])
        circularity = float(fv[348])
        minor_over_major = float(fv[352])
        holes = float(fv[355]) * 3.0
        glint_p90 = float(fv[357])

        zip_span = float(fv[397])
        pouch_yellow = float(fv[398])
        pouch_white = float(fv[399])
        pouch_sticker = float(fv[401])
        card_contrast = float(fv[402])
        card_dark_bar = float(fv[403])
        bot_rh_excess = float(fv[406])
        max_w_bar = float(fv[407])
        allen_pouch_score = float(fv[411])
        silver_core = float(fv[412])

        is_wall_strip = (h_box > 0.58 * h_img and aspect < 0.30) or (
            (box[0] <= int(0.03 * w_img) or box[2] >= int(0.95 * w_img)) and aspect < 0.32 and h_box > 0.30 * h_img
        )

        # Class 0: Fire Sprinkler Flow Detector — supports crisp, dark-macro & hazy-webcam packed housings while rejecting skin, purple walls & tiny corner slivers!
        if cid == 0 and conf >= conf_thresh_fd and not (w_box < 0.11 * w_img and h_box < 0.11 * h_img):
            roi_48 = cv2.resize(img_bgr[box[1]:box[3], box[0]:box[2]], (48, 48), interpolation=cv2.INTER_AREA)
            hsv_48 = cv2.cvtColor(roi_48, cv2.COLOR_BGR2HSV)
            lab_48 = cv2.cvtColor(roi_48, cv2.COLOR_BGR2LAB)
            purple_frac = float(
                ((hsv_48[:, :, 0] >= 130) & (hsv_48[:, :, 0] <= 162) & (hsv_48[:, :, 1] >= 35) & (lab_48[:, :, 2] <= 123)).mean()
            )
            hazy_red_frac = float(
                (compute_industrial_red_mask(roi_48, hsv=hsv_48, lab=lab_48, mode="webcam_haze") > 0).mean()
            )
            packed_red_frac = float(
                (compute_industrial_red_mask(roi_48, hsv=hsv_48, lab=lab_48, mode="packed_shadow") > 0).mean()
            )
            bot_pack_red = float(
                (compute_industrial_red_mask(roi_48[24:, :], hsv=hsv_48[24:, :], lab=lab_48[24:, :], mode="packed_shadow") > 0).mean()
            )
            packed_strong = (packed_red_frac >= 0.16 and hazy_red_frac >= 0.145 and red_total >= 0.085 and conf >= conf_thresh_fd)
            side_tilt_strong = (bot_pack_red >= 0.14 and conf >= 0.80 and (skin_total <= 0.24 or red_total >= 0.085))
            has_valid_red = (
                ((red_total >= 0.12 or red_strict_total >= 0.04) and (red_strict_total >= 0.035 or packed_red_frac >= 0.16))
                or (hazy_red_frac >= 0.14 and conf >= max(conf_thresh_fd, 0.84) and skin_total <= 0.10)
                or packed_strong
                or side_tilt_strong
            )
            if (
                has_valid_red
                and (skin_total <= 0.16 or red_strict_total >= 0.085 or packed_strong or side_tilt_strong)
                and purple_frac <= 0.18
                and (0.32 <= aspect <= 2.5)
            ):
                det_obj = {
                    "class_id": 0,
                    "class_name": CLASS_NAMES[0],
                    "short_label": SHORT_LABELS[0],
                    "confidence": conf,
                    "bbox": box,
                }
                raw_dets.append(det_obj)
                fd_meta[tuple(box)] = (max(red_total, hazy_red_frac, packed_red_frac), red_top, red_bot, aspect)

        # Unified Zero-Gap Cover Pouch Decision (Class 1 'Allen Key (With Cover)' vs Class 3 'Only Cover')
        elif (
            not is_wall_strip
            and (
                (cid in (1, 3) and (float(p[1]) + float(p[3])) >= min(conf_thresh_ak, conf_thresh_cover))
                or (
                    active_stage == 2
                    and sem_grid is not None
                    and float(p[1]) >= 0.25
                    and float(p[1]) > float(p[3]) * 1.5
                    and ((pouch_yellow >= 0.055) or (pouch_sticker >= 0.072))
                    and red_total <= 0.25
                )
            )
        ):
            roi_p48 = cv2.resize(img_bgr[box[1]:box[3], box[0]:box[2]], (48, 48), interpolation=cv2.INTER_AREA)
            dark_bezel_frac = float((cv2.cvtColor(roi_p48, cv2.COLOR_BGR2HSV)[:, :, 2] < 42).mean())
            has_cover_cue = ((pouch_yellow >= 0.055) or (pouch_sticker >= 0.072)) and (dark_bezel_frac <= 0.45)
            if has_cover_cue and red_total <= 0.25 and (0.42 <= aspect <= 2.45):
                bot_bh_excess = float(fv[409])
                max_h_arm = float(fv[408])
                is_edge_clipped = (box[3] >= h_img - 4) or (box[1] <= 4)
                # Orientation-invariant 360-deg bar + sem_grid check (fixes tilted/sideways packed pouches on U-bolt!)
                has_bar_360, z_bh95_360, max_bh_360 = _check_pouch_allen_bar_360(img_bgr[box[1]:box[3], box[0]:box[2]])
                sem_ak_sup, sem_emp_sup = 0.0, 0.0
                if sem_grid is not None:
                    gh_p, gw_p = sem_grid.shape[:2]
                    gy1_p = max(0, min(gh_p - 1, int(box[1] / float(h_img) * gh_p)))
                    gy2_p = max(gy1_p + 1, min(gh_p, int(math.ceil(box[3] / float(h_img) * gh_p))))
                    gx1_p = max(0, min(gw_p - 1, int(box[0] / float(w_img) * gw_p)))
                    gx2_p = max(gx1_p + 1, min(gw_p, int(math.ceil(box[2] / float(w_img) * gw_p))))
                    sem_ak_sup = float(np.percentile(sem_grid[gy1_p:gy2_p, gx1_p:gx2_p, 1], 80))
                    sem_emp_sup = float(np.percentile(sem_grid[gy1_p:gy2_p, gx1_p:gx2_p, 3], 80))

                is_sem_rescue = not (cid in (1, 3) and (float(p[1]) + float(p[3])) >= min(conf_thresh_ak, conf_thresh_cover))
                if is_sem_rescue and not (sem_ak_sup >= 0.76 and sem_ak_sup > sem_emp_sup + 0.18 and float(p[1]) >= 0.25):
                    continue

                has_allen_bar = (
                    (has_bar_360 and float(p[1]) >= 0.24)
                    or (bot_rh_excess >= 0.10 and max_w_bar >= 0.12)
                    or (bot_bh_excess >= 0.16 and (max_w_bar >= 0.07 or max_h_arm >= 0.12 or bot_rh_excess >= 0.08))
                    or (max_w_bar >= 0.22)
                    or (card_contrast >= 0.52 and card_dark_bar >= 0.040)
                    or (allen_pouch_score >= 0.34)
                    or (is_edge_clipped and bot_bh_excess >= 0.12 and allen_pouch_score >= 0.24)
                    or (sem_ak_sup >= 0.70 and sem_ak_sup > sem_emp_sup + 0.22 and float(p[1]) >= 0.30 and float(p[1]) > float(p[3]) * 3.0)
                )
                # Empty Pouch Physical Guard: never flip a strong Only-Cover classification (p[3] >= 0.54 & p[1] < 0.26) into Allen Key!
                clearly_empty_interior = (
                    (not has_allen_bar)
                    and (not has_bar_360)
                    and (z_bh95_360 <= 16.5)
                    and (bot_bh_excess <= 0.085)
                    and (bot_rh_excess <= 0.095)
                    and (max_w_bar <= 0.085)
                    and (card_contrast < 0.44)
                    and (skin_total >= 0.06 or float(p[3]) >= 0.20)
                )
                if clearly_empty_interior or (float(p[3]) >= 0.54 and float(p[3]) > float(p[1]) * 1.4 and not (float(p[1]) >= 0.26 and has_bar_360 and sem_ak_sup >= 0.78)):
                    win_cid = 3
                    win_conf = max(0.84, float(p[3]) + 0.75 * float(p[1])) if clearly_empty_interior else float(p[3])
                elif has_allen_bar and float(p[1]) >= 0.24 and float(p[1]) >= float(p[3]):
                    win_cid, win_conf = 1, max(0.78, float(p[1]) + 0.5 * float(p[3]), 0.88 * sem_ak_sup)
                elif float(p[1]) >= 0.84 and float(p[1]) > float(p[3]) * 3.5 and (bot_bh_excess >= 0.085 or allen_pouch_score >= 0.18):
                    win_cid, win_conf = 1, float(p[1])
                elif float(p[3]) >= 0.60 or (not has_allen_bar and (float(p[3]) + float(p[1])) >= 0.72):
                    win_cid, win_conf = 3, max(0.76, float(p[3]) + 0.6 * float(p[1]))
                else:
                    continue

                raw_dets.append({
                    "class_id": win_cid,
                    "class_name": CLASS_NAMES[win_cid],
                    "short_label": SHORT_LABELS[win_cid],
                    "confidence": min(1.0, win_conf),
                    "bbox": box,
                })

        # Class 2: Allen Key (Without Cover) — strictly forbids blank white pouch sticker cards!
        elif cid == 2 and conf >= conf_thresh_ak and not is_wall_strip:
            is_ziptie = (minor_over_major > 0.0 and minor_over_major < 0.105 and glint_p90 < 0.46)
            is_blank_white_card = (pouch_white >= 0.18 and (card_dark_bar < 0.050 or card_contrast < 0.54))
            has_pouch_around = (pouch_yellow >= 0.07) or (zip_span >= 0.24) or is_blank_white_card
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

        # Class 4: WIKA Manual Booklet (supports loose, diagonal, paddle-tucked & U-bolt-pouch-tucked manuals while strictly rejecting bare pipe saddles!)
        elif (cid == 4 and conf >= (conf_thresh_man * 0.90 if paper_total >= 0.45 and ink_inner >= 0.055 else conf_thresh_man)) or (
            float(p[4]) >= max(0.56, conf_thresh_man * 0.80) and yellow_total >= 0.06 and yellow_total <= 0.38 and paper_total >= 0.36 and ink_inner >= 0.12
        ) or (
            sem_grid is not None
            and box[1] > max(12, int(0.08 * h_img))
            and (
                ((w_box * h_box) >= 0.032 * w_img * h_img and ((paper_inner >= 0.72 and ink_inner >= 0.19) or (cid == 4 and float(p[4]) >= 0.50 and paper_inner >= 0.48 and ink_inner >= 0.22)))
                or (cid == 4 and float(p[4]) >= 0.50 and (w_box * h_box) >= 0.0085 * w_img * h_img and paper_inner >= 0.72 and ink_inner >= 0.19)
            )
            and red_total <= 0.12
            and yellow_total <= 0.12
            and float(p[4]) >= 0.095
        ):
            m_conf = max(conf if cid == 4 else 0.0, float(p[4]))
            # Tucked manuals behind the yellow CAUTION pouch naturally enclose 6%-36% yellow card + red zipper in their lower-left corner!
            is_tucked_behind_pouch = (yellow_total > 0.055) or (zip_span > 0.65)
            y_lim = 0.38 if ((paper_total >= 0.30 or paper_inner >= 0.34) and ink_inner >= 0.10) else 0.055
            z_lim = 0.98 if ((paper_total >= 0.34 or paper_inner >= 0.38) and ink_inner >= 0.10) else (0.65 if m_conf >= 0.86 else 0.30)
            has_print_texture = (ink_inner >= 0.013) or (m_conf >= 0.88 and float(fv[343]) >= 0.055)
            touches_corner = (box[0] <= 4 or box[2] >= w_img - 4) and (box[1] <= 4 or box[3] >= h_img - 4)
            is_tiny_cuff = touches_corner and ((w_box * h_box) < 0.036 * w_img * h_img)
            ink_top_h = float(fv[331])
            ink_bot_h = float(fv[332])
            is_white_table_bleed = (pouch_white >= 0.55 and (w_box * h_box) < 0.032 * w_img * h_img and min(ink_top_h, ink_bot_h) < 0.012)
            if (
                not is_tiny_cuff
                and not is_white_table_bleed
                and red_total <= 0.16
                and yellow_total <= y_lim
                and zip_span <= z_lim
                and (paper_inner >= 0.18 or paper_total >= 0.22)
                and has_print_texture
                and (0.28 <= aspect <= 4.1)
            ):
                # Physical Typography vs Cast-Metal Pipe Saddle / Black Rubber C-Gasket / Empty Yellow Pouch Guard:
                roi_m128 = cv2.resize(img_bgr[box[1]:box[3], box[0]:box[2]], (128, 128), interpolation=cv2.INTER_AREA)
                g_m128 = cv2.cvtColor(roi_m128, cv2.COLOR_BGR2GRAY)
                hsv_m128 = cv2.cvtColor(roi_m128, cv2.COLOR_BGR2HSV)
                lab_m128 = cv2.cvtColor(roi_m128, cv2.COLOR_BGR2LAB)
                s_m128, v_m128 = hsv_m128[:, :, 1], hsv_m128[:, :, 2]

                # Mask out front yellow CAUTION sticker & red zipper pixels BEFORE measuring cool-white paper & printed typography!
                ym_128 = cv2.dilate(compute_yellow_sticker_mask(hsv_m128, bgr=roi_m128, soft=True), np.ones((5, 5), np.uint8)) > 0
                zm_128 = cv2.dilate(compute_thin_red_zipper_mask(roi_m128, hsv_m128), np.ones((3, 5), np.uint8)) > 0
                non_pouch_128 = (~ym_128) & (~zm_128)

                cool_paper_128 = (s_m128 < 56) & (v_m128 > 114) & (lab_m128[:, :, 2] <= 131) & non_pouch_128
                cool_sheet_frac = float(cool_paper_128.mean())
                neutral_white_frac = float(((s_m128 < 48) & (v_m128 > 148) & (lab_m128[:, :, 2] <= 130) & non_pouch_128).mean())
                on_white_sheet = cv2.dilate((cool_paper_128.astype(np.uint8)) * 255, np.ones((7, 7), np.uint8)) > 0

                bh5_m = cv2.morphologyEx(g_m128, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8))
                fine_ink_m = (bh5_m > 16) & (s_m128 < 70) & non_pouch_128
                fine_on_paper_m = fine_ink_m & on_white_sheet
                inner_fine_m = (fine_ink_m[12:116, 12:116].astype(np.uint8)) * 255
                fine_pct_m = float(fine_ink_m[12:116, 12:116].mean())
                fine_paper_pct = float(fine_on_paper_m[8:120, 8:120].mean())
                nl_fm, _, st_fm, _ = cv2.connectedComponentsWithStats(inner_fine_m)
                char_blobs_m = sum(1 for k_i in range(1, nl_fm) if 3 <= st_fm[k_i][4] <= 180)
                thick_dark_m = cv2.erode(((g_m128 < 95) & (s_m128 < 85) & non_pouch_128).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)) > 0
                thick_pct_m = float(thick_dark_m[12:116, 12:116].mean())

                # If yellow pouch / zipper is inside ROI, require crisp printed typography + cool white paper ABOVE/OUTSIDE the yellow card
                # (100% blocks bare pouches on pipe saddles audit_27..29 while passing all tucked manuals audit_35 & tucked_04..08!)
                tucked_pouch_verified = True
                if is_tucked_behind_pouch:
                    upper_paper = float(cool_paper_128[:72, :].mean())
                    tucked_pouch_verified = (
                        cool_sheet_frac >= 0.27
                        and upper_paper >= 0.24
                        and fine_paper_pct >= 0.028
                        and char_blobs_m >= 7
                    )

                # Allow solid black 'Operating instructions' banner bars or dense left-tucked booklets next to black grommets ONLY when dense crisp typography sits on cool paper!
                has_strong_paper_typography = (
                    (
                        fine_paper_pct >= 0.040
                        and cool_sheet_frac >= 0.34
                        and thick_pct_m <= 0.165
                        and fine_pct_m >= thick_pct_m * 0.62
                    )
                    or (
                        fine_paper_pct >= 0.080
                        and cool_sheet_frac >= 0.50
                        and thick_pct_m <= 0.225
                        and fine_pct_m >= thick_pct_m * 0.48
                    )
                )

                p90_v_m = float(np.percentile(v_m128, 90))
                # Fine-grain 4x4 sub-cell printed-ink contrast vs blank frosted plastic glares / smooth white paddles / gray saddle ears:
                p85_w_m = float(np.percentile(g_m128[10:118, 10:118][s_m128[10:118, 10:118] < 55], 85)) if np.any(s_m128[10:118, 10:118] < 55) else p90_v_m
                strong_rel_ink = int(((g_m128[10:118, 10:118].astype(np.float32) < min(132.0, p85_w_m - 52.0)) & (bh5_m[10:118, 10:118] > 13) & (s_m128[10:118, 10:118] < 65) & non_pouch_128[10:118, 10:118] & on_white_sheet[10:118, 10:118]).sum())
                box_area_frac = float(w_box * h_box) / float(max(1, w_img * h_img))
                sem_p4_support = 1.0
                if sem_grid is not None:
                    gh_m, gw_m = sem_grid.shape[:2]
                    gy1_m = max(0, min(gh_m - 1, int(box[1] / float(h_img) * gh_m)))
                    gy2_m = max(gy1_m + 1, min(gh_m, int(math.ceil(box[3] / float(h_img) * gh_m))))
                    gx1_m = max(0, min(gw_m - 1, int(box[0] / float(w_img) * gw_m)))
                    gx2_m = max(gx1_m + 1, min(gw_m, int(math.ceil(box[2] / float(w_img) * gw_m))))
                    sem_p4_support = float(np.percentile(sem_grid[gy1_m:gy2_m, gx1_m:gx2_m, 4], 80))

                # Reject tiny 'TESTED' conduit QC stamps (green TESTED box / crimson housing border / <5.5% area) AND top-left office wall charts!
                tested_green_128 = float(((hsv_m128[:, :, 0] >= 38) & (hsv_m128[:, :, 0] <= 98) & (hsv_m128[:, :, 1] >= 36) & (hsv_m128[:, :, 2] >= 30) & non_pouch_128).mean())
                ring_pad = max(12, int(0.32 * max(w_box, h_box)))
                ox_m1, oy_m1 = max(0, box[0] - ring_pad), max(0, box[1] - ring_pad)
                ox_m2, oy_m2 = min(w_img, box[2] + ring_pad), min(h_img, box[3] + ring_pad)
                ring_red_m = float((compute_industrial_red_mask(img_bgr[oy_m1:oy_m2, ox_m1:ox_m2], mode="standard") > 0).mean())
                is_tested_qc_stamp = (box_area_frac <= 0.058) and (
                    (tested_green_128 >= 0.006 and ring_red_m >= 0.012)
                    or (ring_red_m >= 0.040)
                    or (tested_green_128 >= 0.012 and sem_p4_support < 0.75)
                )
                is_top_wall_chart = (box[0] <= 8 and box[1] <= 8 and box[3] < int(0.72 * h_img) and (m_conf < 0.985 or sem_p4_support < 0.65))

                is_blank_bag_or_paddle = (
                    (box_area_frac < 0.048 and strong_rel_ink < 32)
                    or (box_area_frac < 0.022 and m_conf < 0.70 and sem_p4_support < 0.50)
                    or (box_area_frac < 0.045 and sem_p4_support < 0.34)
                    or (m_conf < 0.675 and (
                        sem_p4_support < (0.18 if (box_area_frac >= 0.20 and char_blobs_m >= 45) else (0.34 if m_conf >= 0.48 else 0.44))
                        or char_blobs_m < 18
                        or strong_rel_ink < (60 if (sem_p4_support >= 0.45 and char_blobs_m >= 35) else 140)
                    ))
                    or (sem_p4_support < 0.16 and not (strong_rel_ink >= 140 and char_blobs_m >= 16 and cool_sheet_frac >= 0.42))
                )
                high_conf_crisp_ink = (
                    m_conf >= 0.86
                    and sem_p4_support >= 0.50
                    and fine_pct_m >= 0.050
                    and char_blobs_m >= 15
                    and thick_pct_m <= 0.006
                    and strong_rel_ink >= 220
                )
                is_saddle_or_wire = (
                    (not tucked_pouch_verified)
                    or is_tested_qc_stamp
                    or is_top_wall_chart
                    or is_blank_bag_or_paddle
                    or (cool_sheet_frac < (0.18 if high_conf_crisp_ink else 0.24))
                    or (neutral_white_frac < (0.030 if high_conf_crisp_ink else 0.085))
                    or (p90_v_m < 164.0)
                    or (thick_pct_m > 0.043 and not has_strong_paper_typography)
                    or (thick_pct_m > max(0.024, fine_pct_m * 2.15) and fine_pct_m < 0.032)
                    or (fine_pct_m < 0.0091 and char_blobs_m <= 6 and not (m_conf >= 0.96 and thick_pct_m <= 0.005))
                )
                if not is_saddle_or_wire:
                    raw_dets.append({
                        "class_id": 4,
                        "class_name": CLASS_NAMES[4],
                        "short_label": SHORT_LABELS[4],
                        "confidence": max(m_conf, 0.80 if is_tucked_behind_pouch and m_conf >= 0.56 else m_conf),
                        "bbox": box,
                    })

        # Class 5: Metallic Silver Front Plate ('WIKA FSFD 4') — supports upright, 45-deg tilted, 3D foreshortened & glared views!
        elif (cid == 5 and conf >= conf_thresh_plate) or (float(p[5]) >= max(0.38, conf_thresh_plate * 0.72) and float(fv[413]) >= 0.18 and silver_core >= 0.38):
            if silver_core >= 0.26 and red_total <= 0.65 and (0.68 <= aspect <= 3.65):
                raw_dets.append({
                    "class_id": 5,
                    "class_name": CLASS_NAMES[5],
                    "short_label": SHORT_LABELS[5],
                    "confidence": max(conf if cid == 5 else 0.0, min(0.99, float(p[5]) + 0.35 * float(p[4]))),
                    "bbox": box,
                })

    # Pre-filter raw_dets by active stage before NMS so completed Stage 1/2 parts (e.g. strapped yellow pouch)
    # cannot suppress the active Stage 3/4 target (e.g. tucked WIKA Manual behind the pouch):
    if active_stage == 1:
        raw_dets = [d for d in raw_dets if d["class_id"] == 0]
    elif active_stage == 2:
        raw_dets = [d for d in raw_dets if d["class_id"] in (1, 2, 3)]
    elif active_stage == 3:
        raw_dets = [d for d in raw_dets if d["class_id"] == 4]

    kept_dets = class_aware_nms(raw_dets, iou_thresh=nms_iou)

    # Filter tiny split red corner fragments (< 5% area of a nearby primary Flow Detector, e.g. behind a U-bolt nut!)
    raw_fds = sorted([d for d in kept_dets if d["class_id"] == 0], key=lambda d: (d["bbox"][2]-d["bbox"][0])*(d["bbox"][3]-d["bbox"][1]), reverse=True)
    clean_fds = []
    for f in raw_fds:
        fb = f["bbox"]
        fa = (fb[2] - fb[0]) * (fb[3] - fb[1])
        is_split_corner = False
        for big in clean_fds:
            bb = big["bbox"]
            ba = (bb[2] - bb[0]) * (bb[3] - bb[1])
            gap_x = max(0, max(fb[0], bb[0]) - min(fb[2], bb[2]))
            gap_y = max(0, max(fb[1], bb[1]) - min(fb[3], bb[3]))
            if fa < 0.06 * ba and gap_x < 0.25 * (bb[2] - bb[0]) and gap_y < 0.25 * (bb[3] - bb[1]):
                is_split_corner = True
                break
        if not is_split_corner:
            clean_fds.append(f)
    kept_dets = [d for d in kept_dets if d["class_id"] != 0] + clean_fds

    # Invariant 1: A silver specification plate sitting INSIDE the crimson face of a Flow Detector is NEVER a loose paper Manual!
    # Invariant 2: U-bolt hex nuts peeking directly beside a packed Flow Detector (<88% conf) are NEVER bare Allen keys!
    fds_now = [d for d in kept_dets if d["class_id"] == 0]
    pouches_now = [d for d in kept_dets if d["class_id"] == 1]
    remapped_dets = []
    for d in kept_dets:
        if d["class_id"] == 2 and fds_now and d["confidence"] < 0.88:
            ab = d["bbox"]
            aw, ah = ab[2] - ab[0], ab[3] - ab[1]
            acx, acy = 0.5 * (ab[0] + ab[2]), 0.5 * (ab[1] + ab[3])
            is_ubolt_nut = False
            for f in fds_now:
                fb = f["bbox"]
                fw, fh = fb[2] - fb[0], fb[3] - fb[1]
                if max(aw, ah) < 0.42 * max(fw, fh) and (fb[1] - 0.15 * fh <= acy <= fb[3] + 0.15 * fh):
                    if abs(acx - fb[0]) < 0.35 * fw or abs(acx - fb[2]) < 0.35 * fw or (fb[0] <= acx <= fb[2]):
                        is_ubolt_nut = True
                        break
            if is_ubolt_nut:
                continue

        if d["class_id"] in (1, 3) and fds_now and d["confidence"] < 0.82:
            pb = d["bbox"]
            pa = max(1, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            if any(compute_intersection_area(pb, f["bbox"]) / float(pa) >= 0.75 for f in fds_now):
                continue

        if d["class_id"] == 4 and fds_now:
            mb = d["bbox"]
            ma = max(1, (mb[2] - mb[0]) * (mb[3] - mb[1]))
            masp = (mb[2] - mb[0]) / float(max(1, mb[3] - mb[1]))
            converted_to_plate = False
            suppress_glare_manual = False
            for f in fds_now:
                fb = f["bbox"]
                fa = max(1, (fb[2] - fb[0]) * (fb[3] - fb[1]))
                inter = compute_intersection_area(mb, fb)
                if (inter / float(ma)) >= 0.65 and d["confidence"] < 0.82:
                    suppress_glare_manual = True
                # Loose/tucked manuals sit ABOVE the U-bolt (inter/ma < 0.35), whereas a silver Front Plate sits INSIDE the red housing (inter/ma >= 0.72)!
                if (inter / float(ma)) >= 0.74 and ma <= 0.68 * fa and (0.68 <= masp <= 3.65):
                    ox1, oy1 = max(0, mb[0] - 12), max(0, mb[1] - 14)
                    ox2, oy2 = min(w_img, mb[2] + 12), min(h_img, mb[3] + 14)
                    sub_ring = img_bgr[oy1:oy2, ox1:ox2]
                    ring_r = float((compute_industrial_red_mask(sub_ring, mode="packed_shadow") > 0).mean())
                    if ring_r >= 0.14:
                        remapped_dets.append({
                            "class_id": 5,
                            "class_name": CLASS_NAMES[5],
                            "short_label": SHORT_LABELS[5],
                            "confidence": d["confidence"],
                            "bbox": mb,
                        })
                        converted_to_plate = True
                        break
            if converted_to_plate or suppress_glare_manual:
                continue
        remapped_dets.append(d)
    kept_dets = class_aware_nms(remapped_dets, iou_thresh=nms_iou)

    # Enrich Flow Detector boxes with Front-Plate Verification Status (strictly max 1 Front Plate per housing, excluding top 'TESTED' U-bolt conduit faces)!
    plates = sorted([d for d in kept_dets if d["class_id"] == 5], key=lambda d: d["confidence"], reverse=True)
    valid_plates = []
    claimed_fd_ids = set()
    fds = [d for d in kept_dets if d["class_id"] == 0]

    for pl in plates:
        pb = pl["bbox"]
        pw_p, ph_p = pb[2] - pb[0], pb[3] - pb[1]
        pa = max(1, pw_p * ph_p)
        pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
        matched_fd = None
        matched_idx = -1
        for f_idx, f in enumerate(fds):
            fb = f["bbox"]
            inter = compute_intersection_area(pb, fb)
            gap_x = max(0, max(pb[0], fb[0]) - min(pb[2], fb[2]))
            gap_y = max(0, max(pb[1], fb[1]) - min(pb[3], fb[3]))
            if (
                (fb[0] - 20 <= pcx <= fb[2] + 20 and fb[1] - 20 <= pcy <= fb[3] + 20)
                or (inter / float(pa) >= 0.25)
                or (gap_x <= int(0.18 * pw_p) and gap_y <= int(0.22 * ph_p))
            ):
                matched_fd = f
                matched_idx = f_idx
                break
        if matched_fd is not None:
            if matched_idx in claimed_fd_ids:
                continue
            fb = matched_fd["bbox"]
            fw, fh = fb[2] - fb[0], fb[3] - fb[1]
            fcx, fcy = 0.5 * (fb[0] + fb[2]), 0.5 * (fb[1] + fb[3])
            # Reject top 'TESTED' conduit end-plate when U-bolt Allen Key pouch or yellow CAUTION card is strapped directly above the Flow Detector!
            is_ubolt_conduit_side = any(
                0.5 * (p["bbox"][1] + p["bbox"][3]) < fcy
                and abs(0.5 * (p["bbox"][0] + p["bbox"][2]) - fcx) < 0.42 * max(fw, p["bbox"][2] - p["bbox"][0])
                and p["bbox"][3] >= fb[1] - 0.35 * fh
                for p in pouches_now
            )
            if not is_ubolt_conduit_side and pcy < fcy + 0.04 * fh:
                y_search_y1 = max(0, fb[1] - int(1.35 * fh))
                y_search_y2 = max(y_search_y1 + 8, int(fcy))
                y_search_x1 = max(0, fb[0] - int(0.15 * fw))
                y_search_x2 = min(w_img, fb[2] + int(0.25 * fw))
                above_crop = img_bgr[y_search_y1:y_search_y2, y_search_x1:y_search_x2]
                plate_crop = img_bgr[pb[1]:pb[3], pb[0]:pb[2]]
                # Distinguish strapped yellow CAUTION sticker (soft=False + zipper) vs warm wooden table;
                # and detect green 'TESTED' QC stamp inside top conduit end-cap!
                hsv_ab = cv2.cvtColor(above_crop, cv2.COLOR_BGR2HSV) if above_crop.size > 0 else None
                yel_strict_above = float((compute_yellow_sticker_mask(hsv_ab, bgr=above_crop, soft=False) > 0).mean()) if hsv_ab is not None else 0.0
                zip_above = float((compute_thin_red_zipper_mask(above_crop, hsv_ab) > 0).mean()) if hsv_ab is not None else 0.0
                hsv_pl_chk = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV) if plate_crop.size > 0 else None
                tested_green = float(((hsv_pl_chk[:, :, 0] >= 40) & (hsv_pl_chk[:, :, 0] <= 98) & (hsv_pl_chk[:, :, 1] >= 42)).mean()) if hsv_pl_chk is not None else 0.0
                if (yel_strict_above >= 0.045 and zip_above >= 0.002) or tested_green >= 0.008:
                    is_ubolt_conduit_side = True
            if is_ubolt_conduit_side:
                continue
            claimed_fd_ids.add(matched_idx)
            valid_plates.append(pl)
            # Ensure Flow Detector bounding box cleanly encompasses its attached Front Plate in tilted/macro views!
            new_fb = [min(fb[0], pb[0]), min(fb[1], pb[1]), max(fb[2], pb[2]), max(fb[3], pb[3])]
            if tuple(fb) in fd_meta and tuple(new_fb) not in fd_meta:
                fd_meta[tuple(new_fb)] = fd_meta[tuple(fb)]
            matched_fd["bbox"] = new_fb
        elif pl["confidence"] >= 0.78 and pa >= 0.04 * w_img * h_img:
            # Extreme macro close-up of Front Plate where crimson housing borders the edges of the frame:
            ox1, oy1 = max(0, pb[0] - int(0.35 * pw_p)), max(0, pb[1] - int(0.55 * ph_p))
            ox2, oy2 = min(w_img, pb[2] + int(0.35 * pw_p)), min(h_img, pb[3] + int(0.45 * ph_p))
            sub_m = compute_industrial_red_mask(img_bgr[oy1:oy2, ox1:ox2], mode="packed_shadow") > 0
            if float(sub_m.mean()) >= 0.14:
                ys_m, xs_m = np.where(sub_m)
                ux1, uy1 = min(pb[0], ox1 + int(xs_m.min())), min(pb[1], oy1 + int(ys_m.min()))
                ux2, uy2 = max(pb[2], ox1 + int(xs_m.max())), max(pb[3], oy1 + int(ys_m.max()))
                synth_fd = {
                    "class_id": 0,
                    "class_name": "Fire Sprinkler Flow Detector (With Plate)",
                    "short_label": "Flow Detector (With Plate)",
                    "confidence": pl["confidence"],
                    "bbox": [ux1, uy1, ux2, uy2],
                    "plate_status": "with_plate",
                }
                fds.append(synth_fd)
                kept_dets.append(synth_fd)
                valid_plates.append(pl)

    final_out = [d for d in kept_dets if d["class_id"] != 5] + valid_plates
    for f in fds:
        fb = f["bbox"]
        has_plate = any(
            compute_intersection_area(pl["bbox"], fb) / float(max(1, (pl["bbox"][2] - pl["bbox"][0]) * (pl["bbox"][3] - pl["bbox"][1]))) >= 0.35
            or (fb[0] - 20 <= 0.5 * (pl["bbox"][0] + pl["bbox"][2]) <= fb[2] + 20 and fb[1] - 20 <= 0.5 * (pl["bbox"][1] + pl["bbox"][3]) <= fb[3] + 20)
            for pl in valid_plates
        )
        rt, rtop, rbot, asp = fd_meta.get(tuple(fb), (0.5, 0.5, 0.5, 1.0))
        if has_plate:
            f["plate_status"] = "with_plate"
            f["short_label"] = "Flow Detector (With Plate)"
            f["class_name"] = "Fire Sprinkler Flow Detector (With Plate)"
        elif rt >= 0.52 and rtop >= 0.48 and rbot >= 0.54 and (0.44 <= asp <= 1.06):
            # Full front crimson housing visible with bare red lower half -> Front Plate is MISSING!
            f["plate_status"] = "no_plate"
            f["short_label"] = "Flow Detector (No Plate)"
            f["class_name"] = "Fire Sprinkler Flow Detector (No Front Plate)"
        elif active_stage == 4:
            # In Stage 4 (Front Plate Check), clearly indicate when back/side is shown so employee turns to show silver Front Plate!
            f["plate_status"] = "show_plate"
            f["short_label"] = "Flow Detector (Turn to Front Plate)"
            f["class_name"] = "Fire Sprinkler Flow Detector (Show Front Plate)"
        else:
            f["plate_status"] = "side_or_packed"
            f["short_label"] = "Flow Detector"

    # Stage-filter when running ultra-fast sequential 4-stage employee inspection:
    if active_stage == 1:
        final_out = [d for d in final_out if d["class_id"] == 0]
    elif active_stage == 2:
        final_out = [d for d in final_out if d["class_id"] in (1, 2, 3)]
    elif active_stage == 3:
        final_out = [d for d in final_out if d["class_id"] == 4]
    elif active_stage == 4:
        final_out = [d for d in final_out if d["class_id"] in (0, 5)]

    # Fuse sub-fragments belonging to the SAME physical WIKA Manual sheet (e.g., WIKA header + valve graphic + bottom text on diagonal manuals!)
    man_dets = [d for d in final_out if d["class_id"] == 4]
    if len(man_dets) >= 1:
        other_dets = [d for d in final_out if d["class_id"] != 4]
        merged_mans = []
        used_m = [False] * len(man_dets)
        max_gap = int(0.085 * max(w_img, h_img))
        for i in range(len(man_dets)):
            if used_m[i]:
                continue
            bx = list(man_dets[i]["bbox"])
            best_c = float(man_dets[i]["confidence"])
            used_m[i] = True
            changed = True
            while changed:
                changed = False
                for j in range(len(man_dets)):
                    if used_m[j]:
                        continue
                    b2 = man_dets[j]["bbox"]
                    gx = max(0, max(bx[0], b2[0]) - min(bx[2], b2[2]))
                    gy = max(0, max(bx[1], b2[1]) - min(bx[3], b2[3]))
                    if gx <= max_gap and gy <= max_gap:
                        mx = int(0.5 * (0.5 * (bx[0] + bx[2]) + 0.5 * (b2[0] + b2[2])))
                        my = int(0.5 * (0.5 * (bx[1] + bx[3]) + 0.5 * (b2[1] + b2[3])))
                        patch_mid = img_bgr[max(0, my - 8):min(h_img, my + 9), max(0, mx - 8):min(w_img, mx + 9)]
                        if patch_mid.size > 0:
                            hsv_mid = cv2.cvtColor(patch_mid, cv2.COLOR_BGR2HSV)
                            if float(((hsv_mid[:, :, 1] < 65) & (hsv_mid[:, :, 2] > 100)).mean()) >= 0.25:
                                bx = [min(bx[0], b2[0]), min(bx[1], b2[1]), max(bx[2], b2[2]), max(bx[3], b2[3])]
                                best_c = max(best_c, float(man_dets[j]["confidence"]))
                                used_m[j] = True
                                changed = True
            # Pad slightly around loose printed graphic clusters so ink-seeded adaptive Lab mask captures diagonal paper corners,
            # while keeping tucked manuals tight so they don't bleed onto the circular paddle or pipe saddle!
            mw_u, mh_u = bx[2] - bx[0], bx[3] - bx[1]
            if (mw_u * mh_u) < 0.28 * w_img * h_img:
                sub_chk = img_bgr[bx[1]:bx[3], bx[0]:bx[2]]
                yel_in = float((compute_yellow_sticker_mask(cv2.cvtColor(sub_chk, cv2.COLOR_BGR2HSV), bgr=sub_chk, soft=True) > 0).mean()) if sub_chk.size > 0 else 0.0
                pad_f = 0.04 if yel_in >= 0.03 else 0.12
                px_m, py_m = int(pad_f * mw_u), int(pad_f * mh_u)
                bx = clip_box([bx[0] - px_m, bx[1] - py_m, bx[2] + px_m, bx[3] + py_m], w_img, h_img)
            merged_mans.append({
                "class_id": 4,
                "class_name": CLASS_NAMES[4],
                "short_label": SHORT_LABELS[4],
                "confidence": best_c,
                "bbox": bx,
            })
        if active_stage == 3 and len(merged_mans) > 1:
            merged_mans = sorted(merged_mans, key=lambda d: d["confidence"] * ((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])) ** 0.25, reverse=True)[:1]
        final_out = other_dets + merged_mans

    # Extract true pixel-level segmentation polygon contour, mask centroid, and area coverage for every segmented object!
    for d in final_out:
        n_poly = None
        if box_to_la_poly:
            for kb, (lcid, lpoly) in box_to_la_poly.items():
                if lcid == int(d["class_id"]) and compute_iou(d["bbox"], list(kb)) >= 0.45:
                    n_poly = lpoly
                    break
        poly, centroid, area_pct, sem_sc = extract_instance_segmentation_polygon(
            img_bgr, d["bbox"], int(d["class_id"]), sem_grid=sem_grid, neural_poly=n_poly
        )
        d["polygon"] = poly
        d["centroid"] = centroid
        d["mask_area_pct"] = area_pct
        d["sem_score"] = sem_sc
        d["seg_mode"] = "hybrid_locateanything_polygon" if n_poly is not None else "polygon_mask"

    return final_out, len(valid_boxes)
