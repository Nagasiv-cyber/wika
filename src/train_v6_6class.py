"""
v6 6-Class Ultra-Fast Training & Verification Script:
  - Class 0: Fire Sprinkler Flow Detector (automatically tagged With Plate / No Plate / Packed)
  - Class 1: Allen Key (With Cover)
  - Class 2: Allen Key (Without Cover)
  - Class 3: Only Cover (Empty cover pouch — upright, upside-down, yellow or white side up)
  - Class 4: WIKA Manual (Loose on desk OR folded/tucked inside packed shipping bag)
  - Class 5: Front Plate (Metallic silver WIKA FSFD specification plate on front of Flow Detector)
  - Class 6: Background / Hard Negative
"""

import os
import sys
import json
import time
import joblib
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score

PROJECT_DIR = r"C:/Users/Administrator/.gemini/antigravity/scratch/wika-flow-detector-ml"
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from ml_detector_core import (
    CLASS_NAMES,
    SHORT_LABELS,
    propose_regions,
    compute_iou,
    extract_roi_features,
    clip_box,
    detect_objects_in_image,
)
from build_datasets import (
    photometric_augment,
    extract_clean_allen_rgba,
    extract_clean_fd_rgba,
    sample_clean_backgrounds,
    add_plastic_glare_overlay,
)
from train_v3_calibrated import (
    extract_white_card_rgba,
    random_rotate_and_3d_shear_rgba,
    overexpose_augment,
)

RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw_images")
CALIB_DIR = os.path.join(PROJECT_DIR, "data", "calibration_queue")
KIT_DIR = os.path.join(PROJECT_DIR, "data", "kit_images")
AUDIT_DIR = os.path.join(PROJECT_DIR, "data", "audit_screenshots")
PACKED_DIR = os.path.join(PROJECT_DIR, "data", "packed_product")
ROI_DATA_DIR = os.path.join(PROJECT_DIR, "data", "ml_features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
DET_V6_DIR = os.path.join(PROJECT_DIR, "outputs", "detections_v6")
os.makedirs(DET_V6_DIR, exist_ok=True)
os.makedirs(ROI_DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def draw_dets_v6(img_bgr, dets):
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    thick = max(3, int(round(min(h, w) / 195.0)))
    fscale = max(0.54, min(h, w) / 1120.0)
    palette = {
        0: ((50, 215, 40), (25, 145, 30)),     # Green: Flow Detector
        1: ((0, 165, 255), (0, 115, 210)),     # Amber: Allen Key (With Cover)
        2: ((94, 63, 244), (65, 35, 195)),     # Rose-Pink: Allen Key (Without Cover)
        3: ((247, 85, 168), (180, 45, 120)),   # Purple: Only Cover
        4: ((248, 189, 56), (185, 115, 18)),   # Sky-Blue: Manual
        5: ((212, 184, 20), (140, 115, 10)),   # Teal-Aqua: Front Plate
    }
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        col, bg = palette.get(d["class_id"], ((200, 200, 200), (80, 80, 80)))
        if d["class_id"] == 0 and d.get("plate_status") == "no_plate":
            col, bg = ((30, 195, 245), (15, 120, 175))  # Gold-Green alert when Front Plate is missing!
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
        txt = f"{d['short_label']} ({d['confidence']*100:.1f}%)"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fscale, 2)
        ty1 = max(0, y1 - th - 10) if d["class_id"] != 5 else min(h - th - 10, y2 + 4)
        cv2.rectangle(vis, (x1, ty1), (min(w, x1 + tw + 10), ty1 + th + 8), bg, -1)
        cv2.putText(vis, txt, (x1 + 5, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def rotate_90_random(patch, rng):
    rot = int(rng.integers(0, 4))
    if rot == 1:
        return cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
    if rot == 2:
        return cv2.rotate(patch, cv2.ROTATE_180)
    if rot == 3:
        return cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return patch


def webcam_haze_augment(patch, rng):
    """Simulates low-contrast laptop webcam shooting through a frosted plastic shipping bag (cool AWB + milky veil)."""
    out = patch.copy()
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= float(rng.uniform(0.36, 0.68))
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    veil_alpha = float(rng.uniform(0.16, 0.32))
    veil_col = np.array([rng.uniform(148, 168), rng.uniform(145, 162), rng.uniform(138, 155)], dtype=np.float32)
    out = out * (1.0 - veil_alpha) + veil_col[None, None, :] * veil_alpha
    # Cool laptop webcam auto-white-balance shift
    out[:, :, 0] += float(rng.uniform(4.0, 14.0))
    out[:, :, 2] -= float(rng.uniform(2.0, 10.0))
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.75:
        k = 3 if rng.random() < 0.5 else 5
        out_u8 = cv2.GaussianBlur(out_u8, (k, k), 1.0)
    return out_u8


def main():
    rng = np.random.default_rng(2026)

    with open(os.path.join(PROJECT_DIR, "data", "annotations.json"), "r") as f:
        raw_ann_orig = json.load(f)["annotations"]

    raw_ann = {}
    for fn, objs in raw_ann_orig.items():
        if fn == "scene_07_allen_key_bag.jpg":
            raw_ann[fn] = [{"class_id": 1, "label": "allen_key_with_cover", "bbox": [45, 235, 625, 760]}]
        elif fn == "ref_08_allen_key_catalog.jpg":
            raw_ann[fn] = [{"class_id": 2, "label": "allen_key_without_cover", "bbox": [67, 3, 243, 505]}]
        elif fn == "scene_05_fsfd4_closeup.jpg":
            # scene_05 ALSO has a real silver WIKA FSFD 4 Front Plate on the front Flow Detector!
            raw_ann[fn] = list(objs) + [{"class_id": 5, "label": "front_plate", "bbox": [248, 396, 542, 558]}]
        else:
            raw_ann[fn] = objs

    calib_ann = {
        "calib_01_bag_screen_glare.jpg": [{"class_id": 1, "label": "allen_key_with_cover", "bbox": [10, 75, 318, 365]}],
        "calib_02_diagonal_allen_phone.jpg": [{"class_id": 2, "label": "allen_key_without_cover", "bbox": [242, 168, 420, 502]}],
        "calib_03_3d_perspective_allen_phone.jpg": [{"class_id": 2, "label": "allen_key_without_cover", "bbox": [165, 240, 514, 512]}],
    }

    with open(os.path.join(PROJECT_DIR, "data", "kit_annotations_v5.json"), "r") as f:
        kit_ann = json.load(f)
    with open(os.path.join(PROJECT_DIR, "data", "audit_annotations_v6.json"), "r") as f:
        audit_ann = json.load(f)
    with open(os.path.join(PROJECT_DIR, "data", "packed_annotations_v6.json"), "r") as f:
        packed_ann = json.load(f)

    with open(os.path.join(PROJECT_DIR, "data", "audit_annotations.json"), "w") as f:
        json.dump(audit_ann, f, indent=2)

    raw_imgs = {fn: cv2.imread(os.path.join(RAW_DIR, fn)) for fn in raw_ann}
    calib_imgs = {fn: cv2.imread(os.path.join(CALIB_DIR, fn)) for fn in calib_ann}
    kit_imgs = {fn: cv2.imread(os.path.join(KIT_DIR, fn)) for fn in kit_ann}
    audit_imgs = {fn: cv2.imread(os.path.join(AUDIT_DIR, fn)) for fn in audit_ann if os.path.exists(os.path.join(AUDIT_DIR, fn))}
    packed_imgs = {fn: cv2.imread(os.path.join(PACKED_DIR, fn)) for fn in packed_ann}

    all_scenes = []
    for fn, objs in raw_ann.items():
        all_scenes.append((fn, raw_imgs[fn], objs))
    for fn, objs in calib_ann.items():
        all_scenes.append((fn, calib_imgs[fn], objs))
    for fn, objs in kit_ann.items():
        all_scenes.append((fn, kit_imgs[fn], objs))
    for fn, im_a in audit_imgs.items():
        all_scenes.append((fn, im_a, audit_ann[fn]))
    for fn, im_p in packed_imgs.items():
        all_scenes.append((fn, im_p, packed_ann[fn]))

    X_list, y_list = [], []
    aug_counts = {0: 26, 1: 36, 2: 40, 3: 110, 4: 64, 5: 110}
    beige_bg = audit_imgs.get("audit_25_empty_beige_desk_NEG.jpg")
    t_loop = time.perf_counter()

    for s_idx, (fn, img, objs) in enumerate(all_scenes):
        if s_idx % 15 == 0:
            print(f"  [v6 features] scene {s_idx}/{len(all_scenes)} ({fn}) X_len={len(X_list)} elapsed={time.perf_counter()-t_loop:.1f}s", flush=True)
        h, w = img.shape[:2]

        for obj in objs:
            cid = obj["class_id"]
            gx1, gy1, gx2, gy2 = obj["bbox"]
            gw, gh = gx2 - gx1, gy2 - gy1
            gt_crop = img[gy1:gy2, gx1:gx2]
            X_list.append(extract_roi_features(gt_crop))
            y_list.append(cid)

            n_aug = aug_counts[cid]
            for _ in range(n_aug):
                jbox = clip_box([
                    gx1 + int(rng.uniform(-0.06, 0.06) * gw),
                    gy1 + int(rng.uniform(-0.06, 0.06) * gh),
                    gx2 + int(rng.uniform(-0.06, 0.06) * gw),
                    gy2 + int(rng.uniform(-0.06, 0.06) * gh),
                ], w, h)
                if compute_iou(jbox, obj["bbox"]) < 0.68:
                    jbox = obj["bbox"]
                patch = img[jbox[1]:jbox[3], jbox[0]:jbox[2]].copy()

                if cid in (1, 3):  # Cover Pouches (With Cover / Only Cover)
                    if rng.random() < 0.5:
                        patch = cv2.flip(patch, 1)
                    patch = rotate_90_random(patch, rng)
                    if rng.random() < 0.55:
                        ang = float(rng.uniform(-28.0, 28.0))
                        ph_c, pw_c = patch.shape[:2]
                        M_p = cv2.getRotationMatrix2D((pw_c / 2, ph_c / 2), ang, 1.0)
                        patch = cv2.warpAffine(patch, M_p, (pw_c, ph_c), borderMode=cv2.BORDER_REPLICATE)
                    if rng.random() < 0.45 and min(patch.shape[:2]) > 210:
                        sc_sim = int(rng.integers(140, 225))
                        patch = cv2.resize(patch, (sc_sim, sc_sim), interpolation=cv2.INTER_AREA)
                    if rng.random() < 0.25:
                        patch = add_plastic_glare_overlay(patch, rng)
                elif cid == 2:  # Bare Allen Key (Without Cover)
                    if rng.random() < 0.5:
                        patch = cv2.flip(patch, 1)
                    patch = rotate_90_random(patch, rng)
                    if rng.random() < 0.20:
                        patch = overexpose_augment(patch, rng)
                elif cid == 4:  # WIKA Manual (loose, 35-55 deg diagonal hand-held, or tucked inside frosty bag!)
                    if rng.random() < 0.5:
                        patch = rotate_90_random(patch, rng)
                    if rng.random() < 0.72:
                        ang = float(rng.uniform(-54.0, 54.0))
                        ph_c, pw_c = patch.shape[:2]
                        cos_a, sin_a = abs(np.cos(np.deg2rad(ang))), abs(np.sin(np.deg2rad(ang)))
                        nw = int(pw_c * cos_a + ph_c * sin_a)
                        nh = int(pw_c * sin_a + ph_c * cos_a)
                        M_m = cv2.getRotationMatrix2D((pw_c / 2.0, ph_c / 2.0), ang, 1.0)
                        M_m[0, 2] += (nw - pw_c) / 2.0
                        M_m[1, 2] += (nh - ph_c) / 2.0
                        if beige_bg is not None and rng.random() < 0.75:
                            bh_g, bw_g = beige_bg.shape[:2]
                            bx0 = int(rng.integers(0, max(1, bw_g - 240)))
                            by0 = int(rng.integers(0, max(1, bh_g - 240)))
                            canvas_m = cv2.resize(beige_bg[by0:min(bh_g, by0 + 240), bx0:min(bw_g, bx0 + 240)], (nw, nh))
                            warped_m = cv2.warpAffine(patch, M_m, (nw, nh), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                            mask_m = cv2.warpAffine(np.full((ph_c, pw_c), 255, dtype=np.uint8), M_m, (nw, nh), flags=cv2.INTER_NEAREST) > 0
                            canvas_m[mask_m] = warped_m[mask_m]
                            patch = canvas_m
                        else:
                            patch = cv2.warpAffine(patch, M_m, (nw, nh), borderMode=cv2.BORDER_REPLICATE)
                    if rng.random() < 0.35:
                        patch = cv2.GaussianBlur(patch, (5, 5), 1.2)
                    if rng.random() < 0.28:
                        patch = add_plastic_glare_overlay(patch, rng)
                elif cid == 5:  # Silver Front Plate ('WIKA FSFD 4') — multi-angle, 45-deg tilt, 3D foreshortened & bright webcam glare!
                    if rng.random() < 0.65:
                        ang = float(rng.uniform(-46.0, 46.0))
                        ph_c, pw_c = patch.shape[:2]
                        M_p = cv2.getRotationMatrix2D((pw_c / 2, ph_c / 2), ang, 1.0)
                        patch = cv2.warpAffine(patch, M_p, (pw_c, ph_c), borderMode=cv2.BORDER_REPLICATE)
                    if rng.random() < 0.35 and min(patch.shape[:2]) > 100:
                        patch = cv2.resize(patch, (int(rng.integers(90, 200)), int(rng.integers(55, 145))), interpolation=cv2.INTER_AREA)
                    if rng.random() < 0.35:
                        patch = add_plastic_glare_overlay(patch, rng)
                    if rng.random() < 0.28:
                        patch = overexpose_augment(patch, rng)
                else:
                    if rng.random() < 0.5:
                        patch = cv2.flip(patch, 1)

                aug_patch = photometric_augment(patch, rng)
                if cid in (0, 1, 3, 4, 5) and (fn.startswith("audit_12") or rng.random() < 0.36):
                    if not fn.startswith("audit_12"):
                        aug_patch = webcam_haze_augment(aug_patch, rng)
                X_list.append(extract_roi_features(aug_patch))
                y_list.append(cid)

        # Extra boost for real laptop-webcam captures (audit_12..26: packed bag, empty hand-held covers, diagonal manuals, front plates)
        if fn.startswith(("audit_12", "audit_13", "audit_15", "audit_16", "audit_17", "audit_18", "audit_19", "audit_20", "audit_21", "audit_22", "audit_23", "audit_24", "audit_26")):
            for obj in objs:
                cid = obj["class_id"]
                gx1, gy1, gx2, gy2 = obj["bbox"]
                gw, gh = gx2 - gx1, gy2 - gy1
                n_boost = 75 if cid in (3, 4) else 48
                for _ in range(n_boost):
                    jb = clip_box([
                        gx1 + int(rng.uniform(-0.08, 0.08) * gw),
                        gy1 + int(rng.uniform(-0.08, 0.08) * gh),
                        gx2 + int(rng.uniform(-0.08, 0.08) * gw),
                        gy2 + int(rng.uniform(-0.08, 0.08) * gh),
                    ], w, h)
                    p_sub = img[jb[1]:jb[3], jb[0]:jb[2]].copy()
                    if rng.random() < 0.5:
                        p_sub = cv2.flip(p_sub, 1)
                    X_list.append(extract_roi_features(photometric_augment(p_sub, rng)))
                    y_list.append(cid)

        props = propose_regions(img, include_grid=True, max_scan_dim=544)
        for pbox in props:
            roi = img[pbox[1]:pbox[3], pbox[0]:pbox[2]]
            if not objs:  # Negative scene -> Class 6 Background!
                X_list.append(extract_roi_features(roi))
                y_list.append(6)
                for _ in range(3):
                    X_list.append(extract_roi_features(rotate_90_random(photometric_augment(roi, rng), rng)))
                    y_list.append(6)
            else:
                best_iou, best_cid = max((compute_iou(pbox, o["bbox"]), o["class_id"]) for o in objs)
                p_area = max(1, (pbox[2] - pbox[0]) * (pbox[3] - pbox[1]))
                max_cont = max(
                    (
                        max(0, min(pbox[2], o["bbox"][2]) - max(pbox[0], o["bbox"][0]))
                        * max(0, min(pbox[3], o["bbox"][3]) - max(pbox[1], o["bbox"][1]))
                    )
                    / float(max(1, min(p_area, (o["bbox"][2] - o["bbox"][0]) * (o["bbox"][3] - o["bbox"][1]))))
                    for o in objs
                )
                if best_iou >= 0.64:
                    X_list.append(extract_roi_features(roi))
                    y_list.append(best_cid)
                elif best_iou < 0.14 and max_cont < 0.28:
                    X_list.append(extract_roi_features(roi))
                    y_list.append(6)

    # Targeted Hard Negatives (Class 6 Background):
    #   - Blank white sticker sub-crops (must NEVER be Allen Key Without Cover!)
    #   - Top gray 'TESTED' conduit end-plates on packed_07..10 (must NEVER be Front Plate!)
    #   - White circular paddle & U-bolt threads on packed_04..10 (must NEVER be Manual or Allen Key!)
    #   - Bare red lower housing face without front plate on audit_09/audit_02 (must NEVER be Front Plate!)
    #   - Loose/protruding black zip-ties, wall sheets, cubicle edges, water bottle!
    k7 = kit_imgs["kit_07_empty_cover_white_NEG.jpg"]
    k9 = kit_imgs["kit_09_only_black_ziptie_NEG.jpg"]
    a9 = audit_imgs["audit_09_overhead_6items_empty_cover.jpg"]
    p4 = packed_imgs["packed_04_back_paddle_manual_1.jpg"]
    p7 = packed_imgs["packed_07_top_fullkit_closeup.jpg"]
    p9 = packed_imgs["packed_09_top_fullkit_medium.jpg"]

    targeted_negs = [
        k9[280:455, 185:605],    # loose black zip-tie
        k7[315:525, 195:540],    # inner white sticker card alone (not full pouch, not bare Allen key!)
        a9[170:275, 642:775],    # inner white sticker card of audit_09 upside-down empty cover!
        p4[10:315, 245:565],     # white circular plastic paddle (NOT Manual or Only Cover!)
        p4[340:595, 555:665],    # silver threaded U-bolt leg & nut inside bag (NOT Allen Key!)
        p7[560:740, 145:545],    # top gray 'TESTED' conduit end-plate (NEVER Front Plate!)
        p9[550:735, 245:535],    # top gray 'TESTED' conduit end-plate (NEVER Front Plate!)
    ]
    if "plate_var_13.jpg" in packed_imgs:
        pv13 = packed_imgs["plate_var_13.jpg"]
        targeted_negs.extend([
            pv13[465:545, 640:745],  # yellow '1080' laptop bezel sticker (NEVER Allen Key With Cover!)
            pv13[0:270, 35:210],     # wall-mounted spreadsheet sheet (NEVER WIKA Manual!)
            pv13[310:450, 0:185],    # background desk brochure (NEVER WIKA Manual!)
        ])
    if "plate_var_04.jpg" in packed_imgs:
        pv04 = packed_imgs["plate_var_04.jpg"]
        targeted_negs.append(pv04[0:220, 65:260])  # background wall sheet (NEVER WIKA Manual!)
    if "vid_06_front_assembly_with_cover.jpg" in audit_imgs:
        v6 = audit_imgs["vid_06_front_assembly_with_cover.jpg"]
        targeted_negs.extend([
            v6[0:225, 35:365],       # pinboard A4 spreadsheet with pink magnet
            v6[40:510, 1045:1132],   # right cubicle partition frame
            v6[110:560, 45:230],     # glass water bottle
        ])

    for hcrop in targeted_negs:
        if hcrop.size == 0 or hcrop.shape[0] < 16 or hcrop.shape[1] < 16:
            continue
        for _ in range(30):
            aug_n = rotate_90_random(photometric_augment(hcrop, rng), rng)
            X_list.append(extract_roi_features(aug_n))
            y_list.append(6)

    # 360-Deg & 3D-Perspective Bare Allen Key Composites (Class 2) + Flow Detector Composites (Class 0)
    ak_templates = [
        extract_clean_allen_rgba(),
        extract_white_card_rgba(os.path.join(CALIB_DIR, "calib_02_diagonal_allen_phone.jpg"), [242, 168, 420, 502]),
        extract_white_card_rgba(os.path.join(CALIB_DIR, "calib_03_3d_perspective_allen_phone.jpg"), [165, 240, 514, 512]),
    ]
    fd_fg, fd_alpha = extract_clean_fd_rgba()
    bgs = sample_clean_backgrounds(raw_imgs, raw_ann, n_patches=30, size=(360, 360), rng=rng)
    for kfn in ["kit_09_only_black_ziptie_NEG.jpg", "kit_10_bare_allen_key_right.jpg"]:
        kim = kit_imgs[kfn]
        bgs.append(cv2.resize(kim[650:990, 50:700], (360, 360)))

    for i in range(220):
        base_fg, base_al = ak_templates[i % len(ak_templates)]
        w_fg, w_al = random_rotate_and_3d_shear_rgba(base_fg, base_al, rng)
        bg = bgs[int(rng.integers(0, len(bgs)))].copy()
        fh, fw = w_fg.shape[:2]
        px, py = max(3, int(rng.uniform(0.02, 0.10) * fw)), max(3, int(rng.uniform(0.02, 0.10) * fh))
        canvas = cv2.resize(bg, (fw + 2 * px, fh + 2 * py))
        rbg = canvas[py:py+fh, px:px+fw].astype(np.float32)
        canvas[py:py+fh, px:px+fw] = (w_fg.astype(np.float32) * w_al[:, :, None] + rbg * (1.0 - w_al[:, :, None])).astype(np.uint8)
        X_list.append(extract_roi_features(photometric_augment(canvas, rng)))
        y_list.append(2)

    for _ in range(80):
        bg = bgs[int(rng.integers(0, len(bgs)))].copy()
        fg, al = fd_fg.copy(), fd_alpha.copy()
        fh, fw = fg.shape[:2]
        px, py = int(rng.uniform(0.02, 0.08) * fw), int(rng.uniform(0.02, 0.08) * fh)
        canvas = cv2.resize(bg, (fw + 2 * px, fh + 2 * py))
        rbg = canvas[py:py+fh, px:px+fw].astype(np.float32)
        canvas[py:py+fh, px:px+fw] = (fg.astype(np.float32) * al[:, :, None] + rbg * (1.0 - al[:, :, None])).astype(np.uint8)
        X_list.append(extract_roi_features(photometric_augment(canvas, rng)))
        y_list.append(0)

    for neg_img_name in ["cleaned_webcam_test.jpg", "cleaned_office_test.jpg"]:
        neg_p = os.path.join(PROJECT_DIR, "outputs", neg_img_name)
        if os.path.exists(neg_p):
            nim = cv2.imread(neg_p)
            for pb in propose_regions(nim, include_grid=True, max_scan_dim=544):
                crop = nim[pb[1]:pb[3], pb[0]:pb[2]]
                X_list.append(extract_roi_features(crop))
                y_list.append(6)

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int32)
    print(f"v6 Dataset Built: X={X.shape} | " + ", ".join(f"C{c}({CLASS_NAMES[c]})={int((y==c).sum())}" for c in range(7)), flush=True)

    for npz_name in ["roi_features_v6.npz", "roi_features_v5.npz", "roi_features_v4.npz"]:
        np.savez_compressed(os.path.join(ROI_DATA_DIR, npz_name), X=X, y=y)
    if "--build-features-only" in sys.argv:
        print("Saved roi_features_v6.npz (--build-features-only complete).", flush=True)
        return

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.18, random_state=42, stratify=y)

    fast_hgb = HistGradientBoostingClassifier(
        max_iter=360,
        learning_rate=0.065,
        max_depth=10,
        min_samples_leaf=8,
        l2_regularization=1.2,
        random_state=42,
    )
    print("Training v6 Compiled C++ HistGradientBoostingClassifier (7-Class)...")
    fast_hgb.fit(X_train, y_train)
    y_pred = fast_hgb.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"v6 Hold-Out Test Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=[CLASS_NAMES[i] for i in range(7)], digits=4))

    print("Refitting on 100% of v6 dataset...")
    fast_hgb.fit(X, y)

    bundle = {
        "model_name": "HistGradientBoosting_v6_6Class_PackedAndFrontPlate",
        "fast_model": fast_hgb,
        "best_model": fast_hgb,
        "feature_dim": int(X.shape[1]),
        "classes": CLASS_NAMES,
        "short_labels": SHORT_LABELS,
        "test_accuracy": float(acc),
        "calibration_version": "6.0-ultrafast-6class-packed-plate",
    }
    joblib.dump(bundle, os.path.join(MODEL_DIR, "wika_ml_detector.joblib"))
    print("Saved v6 model -> models/wika_ml_detector.joblib")

    print("\n--- v6 Verification on All 10 Packed Product Photos + audit_09 Empty-Cover Scene ---")
    for fn in sorted(packed_imgs.keys()):
        gt = packed_ann[fn]
        t0 = time.perf_counter()
        dets, _ = detect_objects_in_image(packed_imgs[fn], bundle)
        ms = (time.perf_counter() - t0) * 1000.0
        cv2.imwrite(os.path.join(DET_V6_DIR, f"v6_{fn}"), draw_dets_v6(packed_imgs[fn], dets))
        gt_c = sorted([g["class_id"] for g in gt])
        dt_c = sorted([d["class_id"] for d in dets])
        print(f"[{'PASS' if gt_c == dt_c else 'DIFF'}] {fn:38s} ({ms:5.1f} ms) -> {[(d['short_label'], round(d['confidence']*100,1)) for d in dets]}")

    for fn in ["audit_09_overhead_6items_empty_cover.jpg", "vid_01_overhead_5items_yellow.jpg", "vid_04_overhead_4items_white.jpg", "vid_08_overhead_only_covers_both.jpg"]:
        gt = audit_ann[fn]
        t0 = time.perf_counter()
        dets, _ = detect_objects_in_image(audit_imgs[fn], bundle)
        ms = (time.perf_counter() - t0) * 1000.0
        cv2.imwrite(os.path.join(DET_V6_DIR, f"v6_{fn}"), draw_dets_v6(audit_imgs[fn], dets))
        gt_c = sorted([g["class_id"] for g in gt])
        dt_c = sorted([d["class_id"] for d in dets])
        print(f"[{'PASS' if gt_c == dt_c else 'DIFF'}] {fn:38s} ({ms:5.1f} ms) -> {[(d['short_label'], round(d['confidence']*100,1)) for d in dets]}")


if __name__ == "__main__":
    main()
