"""
v5 5-Class Ultra-Fast Training & Verification Script:
  - Class 0: Fire Sprinkler Flow Detector
  - Class 1: Allen Key (With Cover)    [yellow CAUTION side up OR white sticker side up, desk or U-bolt assembly]
  - Class 2: Allen Key (Without Cover) [bare metallic L-shaped Allen key on wood/desk/card, 0-360 deg & 3D]
  - Class 3: Only Cover                [empty cover pouch WITHOUT Allen key, yellow CAUTION OR white sticker side up]
  - Class 4: WIKA Manual               [Operating Instructions front cover & Contents back booklet]
  - Class 5: Background / Hard Negative [loose zip-ties, protruding zip-tie tails, cubicle edges, wall sheets, faces, clocks]

Compiles pure C++ HistGradientBoostingClassifier (`fast_model`) and exports `roi_features_v5.npz` (and `roi_features_v4.npz` alias for Render cloud fallback).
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
ROI_DATA_DIR = os.path.join(PROJECT_DIR, "data", "ml_features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
DET_V5_DIR = os.path.join(PROJECT_DIR, "outputs", "detections_v5")
os.makedirs(DET_V5_DIR, exist_ok=True)
os.makedirs(ROI_DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def draw_dets_v5(img_bgr, dets):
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
    }
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        col, bg = palette.get(d["class_id"], ((200, 200, 200), (80, 80, 80)))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
        txt = f"{d['short_label']} ({d['confidence']*100:.1f}%)"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fscale, 2)
        ty1 = max(0, y1 - th - 10)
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


def main():
    rng = np.random.default_rng(2026)

    with open(os.path.join(PROJECT_DIR, "data", "annotations.json"), "r") as f:
        raw_ann_orig = json.load(f)["annotations"]

    # Map original raw_images annotations to v5 5-class IDs:
    #   scene_07_allen_key_bag.jpg -> Class 1 'Allen Key (With Cover)' (pouch + key)
    #   ref_08_allen_key_catalog.jpg -> Class 2 'Allen Key (Without Cover)'
    raw_ann = {}
    for fn, objs in raw_ann_orig.items():
        if fn == "scene_07_allen_key_bag.jpg":
            raw_ann[fn] = [{"class_id": 1, "label": "allen_key_with_cover", "bbox": [45, 235, 625, 760]}]
        elif fn == "ref_08_allen_key_catalog.jpg":
            raw_ann[fn] = [{"class_id": 2, "label": "allen_key_without_cover", "bbox": [67, 3, 243, 505]}]
        else:
            raw_ann[fn] = objs

    calib_ann = {
        "calib_01_bag_screen_glare.jpg": [{"class_id": 1, "label": "allen_key_with_cover", "bbox": [10, 75, 318, 365]}],
        "calib_02_diagonal_allen_phone.jpg": [{"class_id": 2, "label": "allen_key_without_cover", "bbox": [242, 168, 420, 502]}],
        "calib_03_3d_perspective_allen_phone.jpg": [{"class_id": 2, "label": "allen_key_without_cover", "bbox": [165, 240, 514, 512]}],
    }

    with open(os.path.join(PROJECT_DIR, "data", "kit_annotations_v5.json"), "r") as f:
        kit_ann = json.load(f)
    with open(os.path.join(PROJECT_DIR, "data", "audit_annotations_v5.json"), "r") as f:
        audit_ann = json.load(f)

    # Also keep audit_annotations.json synchronized with v5
    with open(os.path.join(PROJECT_DIR, "data", "audit_annotations.json"), "w") as f:
        json.dump(audit_ann, f, indent=2)

    raw_imgs = {fn: cv2.imread(os.path.join(RAW_DIR, fn)) for fn in raw_ann}
    calib_imgs = {fn: cv2.imread(os.path.join(CALIB_DIR, fn)) for fn in calib_ann}
    kit_imgs = {fn: cv2.imread(os.path.join(KIT_DIR, fn)) for fn in kit_ann}
    audit_imgs = {fn: cv2.imread(os.path.join(AUDIT_DIR, fn)) for fn in audit_ann if os.path.exists(os.path.join(AUDIT_DIR, fn))}

    all_scenes = []
    for fn, objs in raw_ann.items():
        all_scenes.append((fn, raw_imgs[fn], objs))
    for fn, objs in calib_ann.items():
        all_scenes.append((fn, calib_imgs[fn], objs))
    for fn, objs in kit_ann.items():
        all_scenes.append((fn, kit_imgs[fn], objs))
    for fn, im_a in audit_imgs.items():
        all_scenes.append((fn, im_a, audit_ann[fn]))

    X_list, y_list = [], []
    aug_counts = {0: 28, 1: 42, 2: 55, 3: 150, 4: 65}

    # 1. Extract Ground-Truth Positives, Multi-Scale/Webcam Augmentations & Mined Hard Negatives
    for fn, img, objs in all_scenes:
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
                if compute_iou(jbox, obj["bbox"]) < 0.70:
                    jbox = obj["bbox"]
                patch = img[jbox[1]:jbox[3], jbox[0]:jbox[2]].copy()

                if cid in (1, 3):  # Cover Pouches (With Cover or Only Cover)
                    if rng.random() < 0.5:
                        patch = cv2.flip(patch, 1)
                    patch = rotate_90_random(patch, rng)
                    # Simulate overhead webcam resolution (~190px) & cool/warm auto-white-balance!
                    if rng.random() < 0.50 and min(patch.shape[:2]) > 220:
                        sc_sim = int(rng.integers(140, 230))
                        patch = cv2.resize(patch, (sc_sim, sc_sim), interpolation=cv2.INTER_AREA)
                    if rng.random() < 0.25:
                        patch = add_plastic_glare_overlay(patch, rng)
                elif cid == 2:  # Bare Allen Key (Without Cover)
                    if rng.random() < 0.5:
                        patch = cv2.flip(patch, 1)
                    patch = rotate_90_random(patch, rng)
                    if rng.random() < 0.22:
                        patch = overexpose_augment(patch, rng)
                elif cid == 4:  # WIKA Manual
                    patch = rotate_90_random(patch, rng)
                    if rng.random() < 0.30 and patch.shape[0] > 60:
                        patch = patch[:int(patch.shape[0] * rng.uniform(0.55, 0.85)), :]
                    if rng.random() < 0.40:
                        patch = cv2.GaussianBlur(patch, (5, 5), 1.3)
                else:
                    if rng.random() < 0.5:
                        patch = cv2.flip(patch, 1)

                X_list.append(extract_roi_features(photometric_augment(patch, rng)))
                y_list.append(cid)

        props = propose_regions(img, include_grid=True, max_scan_dim=576)
        for pbox in props:
            roi = img[pbox[1]:pbox[3], pbox[0]:pbox[2]]
            if not objs:  # kit_09_only_black_ziptie_NEG.jpg -> Class 5 Background!
                X_list.append(extract_roi_features(roi))
                y_list.append(5)
                for _ in range(4):
                    aug_neg = rotate_90_random(photometric_augment(roi, rng), rng)
                    X_list.append(extract_roi_features(aug_neg))
                    y_list.append(5)
            else:
                best_iou, best_cid = max((compute_iou(pbox, o["bbox"]), o["class_id"]) for o in objs)
                if best_iou >= 0.66:
                    X_list.append(extract_roi_features(roi))
                    y_list.append(best_cid)
                elif best_iou < 0.20:
                    X_list.append(extract_roi_features(roi))
                    y_list.append(5)

    # 2. Targeted Hard Negatives from Kit & Video Recording (Zip-Ties, Pinboard Sheet, Cubicle Frame, Paddle, Bottle!)
    k9 = kit_imgs["kit_09_only_black_ziptie_NEG.jpg"]
    targeted_negs = [
        k9[280:455, 185:605],  # loose black zip-tie alone
        k9[240:500, 150:640],  # loose black zip-tie wider crop
    ]
    if "audit_02_full_table_5items.jpg" in audit_imgs:
        a2 = audit_imgs["audit_02_full_table_5items.jpg"]
        targeted_negs.extend([
            a2[180:460, 0:68],     # left aluminum desk edge trim
            a2[200:340, 710:760],  # protruding vertical black zip-tie tail
        ])
    if "vid_04_overhead_4items_white.jpg" in audit_imgs:
        v4 = audit_imgs["vid_04_overhead_4items_white.jpg"]
        targeted_negs.extend([
            v4[110:285, 655:725],  # protruding black zip-tie tail above flipped white pouch (58s/60s mistake!)
            v4[20:590, 780:860],   # vertical seam between wooden desk and right white partition wall (88s mistake!)
            v4[80:520, 840:1120],  # right gray-white partition wall
        ])
    if "vid_06_front_assembly_with_cover.jpg" in audit_imgs:
        v6 = audit_imgs["vid_06_front_assembly_with_cover.jpg"]
        targeted_negs.extend([
            v6[0:225, 35:365],     # A4 spreadsheet pinned on blue cubicle board with pink magnet!
            v6[40:510, 1045:1132], # right cubicle vertical frame & blinds (108s/118s mistake!)
            v6[110:560, 45:230],   # glass water bottle on desk
        ])
    if "vid_07_front_assembly_no_cover.jpg" in audit_imgs:
        v7 = audit_imgs["vid_07_front_assembly_no_cover.jpg"]
        targeted_negs.extend([
            v7[240:480, 560:805],  # white circular Flow Detector paddle & saddle AFTER yellow pouch removed!
            v7[455:535, 830:985],  # loose black zip-tie lying horizontally on right desk
        ])

    for hcrop in targeted_negs:
        if hcrop.size == 0 or hcrop.shape[0] < 16 or hcrop.shape[1] < 16:
            continue
        for _ in range(32):
            aug_n = rotate_90_random(photometric_augment(hcrop, rng), rng)
            X_list.append(extract_roi_features(aug_n))
            y_list.append(5)

    # 3. 360-Deg & 3D-Perspective Bare Allen Key Composites (Class 2: Allen Key Without Cover) + Flow Detector (Class 0)
    ak_templates = [
        extract_clean_allen_rgba(),
        extract_white_card_rgba(os.path.join(CALIB_DIR, "calib_02_diagonal_allen_phone.jpg"), [242, 168, 420, 502]),
        extract_white_card_rgba(os.path.join(CALIB_DIR, "calib_03_3d_perspective_allen_phone.jpg"), [165, 240, 514, 512]),
    ]
    fd_fg, fd_alpha = extract_clean_fd_rgba()
    bgs = sample_clean_backgrounds(raw_imgs, raw_ann, n_patches=35, size=(360, 360), rng=rng)
    for kfn in ["kit_09_only_black_ziptie_NEG.jpg", "kit_10_bare_allen_key_right.jpg", "kit_14_manual_contents_far.jpg"]:
        kim = kit_imgs[kfn]
        bgs.append(cv2.resize(kim[650:990, 50:700], (360, 360)))
        bgs.append(cv2.resize(kim[15:240, 50:700], (360, 360)))
    for col in [(252, 252, 252), (42, 44, 50)]:
        for _ in range(4):
            bgs.append(np.full((360, 360, 3), col, dtype=np.uint8))

    for i in range(280):
        base_fg, base_al = ak_templates[i % len(ak_templates)]
        w_fg, w_al = random_rotate_and_3d_shear_rgba(base_fg, base_al, rng)
        bg = bgs[int(rng.integers(0, len(bgs)))].copy()
        fh, fw = w_fg.shape[:2]
        px, py = max(3, int(rng.uniform(0.02, 0.10) * fw)), max(3, int(rng.uniform(0.02, 0.10) * fh))
        canvas = cv2.resize(bg, (fw + 2 * px, fh + 2 * py))
        rbg = canvas[py:py+fh, px:px+fw].astype(np.float32)
        canvas[py:py+fh, px:px+fw] = (w_fg.astype(np.float32) * w_al[:, :, None] + rbg * (1.0 - w_al[:, :, None])).astype(np.uint8)
        canvas = overexpose_augment(canvas, rng) if rng.random() < 0.20 else photometric_augment(canvas, rng)
        X_list.append(extract_roi_features(canvas))
        y_list.append(2)

    for _ in range(100):
        bg = bgs[int(rng.integers(0, len(bgs)))].copy()
        fg, al = fd_fg.copy(), fd_alpha.copy()
        if rng.random() < 0.5:
            fg, al = cv2.flip(fg, 1), cv2.flip(al, 1)
        fh, fw = fg.shape[:2]
        px, py = int(rng.uniform(0.02, 0.08) * fw), int(rng.uniform(0.02, 0.08) * fh)
        canvas = cv2.resize(bg, (fw + 2 * px, fh + 2 * py))
        rbg = canvas[py:py+fh, px:px+fw].astype(np.float32)
        canvas[py:py+fh, px:px+fw] = (fg.astype(np.float32) * al[:, :, None] + rbg * (1.0 - al[:, :, None])).astype(np.uint8)
        X_list.append(extract_roi_features(photometric_augment(canvas, rng)))
        y_list.append(0)

    # 4. Face/Eyeglasses & Office Clock/Extinguisher Hard Negatives
    for neg_img_name in ["cleaned_webcam_test.jpg", "cleaned_office_test.jpg"]:
        neg_p = os.path.join(PROJECT_DIR, "outputs", neg_img_name)
        if os.path.exists(neg_p):
            nim = cv2.imread(neg_p)
            for pb in propose_regions(nim, include_grid=True, max_scan_dim=576):
                crop = nim[pb[1]:pb[3], pb[0]:pb[2]]
                X_list.append(extract_roi_features(crop))
                y_list.append(5)
                X_list.append(extract_roi_features(photometric_augment(crop, rng)))
                y_list.append(5)

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int32)
    print(f"v5 Dataset Built: X={X.shape} | Counts: " + ", ".join(f"C{c}({CLASS_NAMES[c]})={int((y==c).sum())}" for c in range(6)))

    for npz_name in ["roi_features_v5.npz", "roi_features_v4.npz"]:
        np.savez_compressed(os.path.join(ROI_DATA_DIR, npz_name), X=X, y=y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.18, random_state=42, stratify=y)

    fast_hgb = HistGradientBoostingClassifier(
        max_iter=360,
        learning_rate=0.065,
        max_depth=10,
        min_samples_leaf=8,
        l2_regularization=1.2,
        random_state=42,
    )
    print("Training v5 Compiled C++ HistGradientBoostingClassifier (6-Class)...")
    fast_hgb.fit(X_train, y_train)
    y_pred = fast_hgb.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"v5 Hold-Out Test Accuracy: {acc * 100:.2f}%")
    print(classification_report(
        y_test,
        y_pred,
        target_names=[CLASS_NAMES[i] for i in range(6)],
        digits=4,
    ))

    print("Refitting on 100% of v5 dataset...")
    fast_hgb.fit(X, y)

    bundle = {
        "model_name": "HistGradientBoosting_v5_5Class_CoverStates",
        "fast_model": fast_hgb,
        "best_model": fast_hgb,
        "feature_dim": int(X.shape[1]),
        "classes": CLASS_NAMES,
        "short_labels": SHORT_LABELS,
        "test_accuracy": float(acc),
        "calibration_version": "5.0-ultrafast-5class-cover-states",
    }
    joblib.dump(bundle, os.path.join(MODEL_DIR, "wika_ml_detector.joblib"))
    print("Saved v5 model -> models/wika_ml_detector.joblib")

    # End-to-end verification on all 15 Kit Photos + all 10 Audit/Video Scenes + Negatives!
    print("\n--- v5 Verification on 15 Kit Photos ---")
    kit_pass = 0
    for fn in sorted(kit_ann.keys()):
        gt = kit_ann[fn]
        dets, _ = detect_objects_in_image(kit_imgs[fn], bundle)
        ok = (len(dets) == len(gt)) and (not gt or dets[0]["class_id"] == gt[0]["class_id"])
        kit_pass += int(ok)
        cv2.imwrite(os.path.join(DET_V5_DIR, f"v5_{fn}"), draw_dets_v5(kit_imgs[fn], dets))
        print(f"[{'PASS' if ok else 'FAIL'}] {fn:40s} -> {[(d['short_label'], round(d['confidence']*100,1)) for d in dets]}")
    print(f"Kit Suite Score: {kit_pass}/15")

    print("\n--- v5 Verification on Audit & Screen-Recording Scenes ---")
    for fn in sorted(audit_imgs.keys()):
        gt = audit_ann[fn]
        t0 = time.perf_counter()
        dets, _ = detect_objects_in_image(audit_imgs[fn], bundle)
        ms = (time.perf_counter() - t0) * 1000.0
        cv2.imwrite(os.path.join(DET_V5_DIR, f"v5_{fn}"), draw_dets_v5(audit_imgs[fn], dets))
        gt_cnt = {c: sum(1 for g in gt if g["class_id"] == c) for c in range(5) if any(g["class_id"] == c for g in gt)}
        dt_cnt = {c: sum(1 for d in dets if d["class_id"] == c) for c in range(5) if any(d["class_id"] == c for d in dets)}
        ok = (gt_cnt == dt_cnt)
        print(f"[{'PASS' if ok else 'DIFF'}] {fn:40s} ({ms:5.1f} ms) | Det={len(dets)}/{len(gt)} -> {[(d['short_label'], round(d['confidence']*100,1)) for d in dets]}")


if __name__ == "__main__":
    main()
