"""
v8.0 Pixel-Level Semantic & Polygon-Mask Image Segmentation Training Script:
  - Builds ground-truth pixel segmentation masks across ALL previous datasets:
      raw_images, calibration_queue, kit_images, audit_screenshots (audit_01..14 + vid_01..08),
      packed_product (packed_01..10 + fullset_01..04 + plate_var_01..14), and office/webcam negatives.
  - Trains:
      1) pixel_seg_model: Compiled 7-Class Dense Superpixel Semantic Segmenter (36-D grid features -> 24x24x7 probability heatmaps)
      2) fast_model / best_model: Compiled 7-Class Mask-Attentive Instance Classifier (416-D features on 18,000+ segmented instances)
  - Saves unified v8 segmentation bundle to models/wika_ml_detector.joblib.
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
    extract_dense_pixel_grid_features,
    extract_gt_object_pixel_mask,
    extract_roi_features,
    render_segmentation_overlay,
    detect_objects_in_image,
    clip_box,
)
from build_datasets import photometric_augment, add_plastic_glare_overlay

RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw_images")
CALIB_DIR = os.path.join(PROJECT_DIR, "data", "calibration_queue")
KIT_DIR = os.path.join(PROJECT_DIR, "data", "kit_images")
AUDIT_DIR = os.path.join(PROJECT_DIR, "data", "audit_screenshots")
PACKED_DIR = os.path.join(PROJECT_DIR, "data", "packed_product")
ROI_DATA_DIR = os.path.join(PROJECT_DIR, "data", "ml_features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
SEG_OUT_DIR = os.path.join(PROJECT_DIR, "outputs", "segmentation_v8")
os.makedirs(SEG_OUT_DIR, exist_ok=True)


def webcam_haze_augment(patch, rng):
    out = patch.copy()
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= float(rng.uniform(0.38, 0.70))
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    veil_alpha = float(rng.uniform(0.15, 0.28))
    veil_col = np.array([rng.uniform(148, 166), rng.uniform(145, 160), rng.uniform(138, 154)], dtype=np.float32)
    out = out * (1.0 - veil_alpha) + veil_col[None, None, :] * veil_alpha
    out[:, :, 0] += float(rng.uniform(4.0, 12.0))
    out[:, :, 2] -= float(rng.uniform(2.0, 9.0))
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), 0.9)
    return out_u8


def build_scene_gt_pixel_label_map(img_bgr, objs, grid_n=24):
    """
    Creates a full-resolution pixel label map (values 0..6, default 6=Background) from true object foreground pixel masks,
    then downsamples onto the 24x24 semantic grid by majority foreground class per superpixel cell!
    """
    h, w = img_bgr.shape[:2]
    pix_lbl = np.full((h, w), 6, dtype=np.uint8)

    # Paint larger parent objects first, then finer nested objects (e.g. Front Plate class 5 on top of Flow Detector class 0!)
    ordered_objs = sorted(
        objs,
        key=lambda o: (1 if o["class_id"] == 5 else 0, -((o["bbox"][2] - o["bbox"][0]) * (o["bbox"][3] - o["bbox"][1]))),
    )
    for o in ordered_objs:
        cid = int(o["class_id"])
        x1, y1, x2, y2 = clip_box(o["bbox"], w, h)
        roi = img_bgr[y1:y2, x1:x2]
        if roi.shape[0] < 8 or roi.shape[1] < 8:
            continue
        fg_mask = extract_gt_object_pixel_mask(roi, cid)
        sub_lbl = pix_lbl[y1:y2, x1:x2]
        sub_lbl[fg_mask > 0] = cid

    # Downsample to (grid_n, grid_n) cells: if >= 28% of cell pixels belong to a target class (0..5), assign dominant target class!
    small_lbl = cv2.resize(pix_lbl, (grid_n * 8, grid_n * 8), interpolation=cv2.INTER_NEAREST)
    cells = small_lbl.reshape(grid_n, 8, grid_n, 8)
    grid_y = np.full((grid_n, grid_n), 6, dtype=np.int32)
    for gy in range(grid_n):
        for gx in range(grid_n):
            block = cells[gy, :, gx, :].ravel()
            fg = block[block < 6]
            if len(fg) >= 18:  # >= 28% of 64 pixels
                vals, cnts = np.unique(fg, return_counts=True)
                # Prioritize Front Plate (5) if significant inside cell
                if 5 in vals and cnts[list(vals).index(5)] >= 14:
                    grid_y[gy, gx] = 5
                else:
                    grid_y[gy, gx] = int(vals[int(np.argmax(cnts))])
    return grid_y.ravel()


def main():
    t_start = time.perf_counter()
    rng = np.random.default_rng(202608)

    with open(os.path.join(PROJECT_DIR, "data", "annotations.json"), "r") as f:
        raw_ann_orig = json.load(f)["annotations"]

    raw_ann = {}
    for fn, objs in raw_ann_orig.items():
        if fn == "scene_07_allen_key_bag.jpg":
            raw_ann[fn] = [{"class_id": 1, "label": "allen_key_with_cover", "bbox": [45, 235, 625, 760]}]
        elif fn == "ref_08_allen_key_catalog.jpg":
            raw_ann[fn] = [{"class_id": 2, "label": "allen_key_without_cover", "bbox": [67, 3, 243, 505]}]
        elif fn == "scene_05_fsfd4_closeup.jpg":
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

    # Also include fullset_01..04 explicitly!
    fullset_extra = {
        "fullset_04_table_complete_with_plate.jpg": [
            {"class_id": 0, "label": "flow_detector", "bbox": [38, 76, 368, 478]},
            {"class_id": 5, "label": "front_plate", "bbox": [68, 344, 274, 440]},
            {"class_id": 4, "label": "manual", "bbox": [344, 88, 528, 314]},
            {"class_id": 1, "label": "allen_key_with_cover", "bbox": [306, 370, 562, 608]},
        ]
    }

    all_scenes = []
    for folder, ann_dict in [
        (RAW_DIR, raw_ann),
        (CALIB_DIR, calib_ann),
        (KIT_DIR, kit_ann),
        (AUDIT_DIR, audit_ann),
        (PACKED_DIR, packed_ann),
        (PACKED_DIR, fullset_extra),
    ]:
        for fn, objs in ann_dict.items():
            p = os.path.join(folder, fn)
            if os.path.exists(p):
                im = cv2.imread(p)
                if im is not None:
                    all_scenes.append((fn, im, objs))

    for neg_fn in ["cleaned_webcam_test.jpg", "cleaned_office_test.jpg"]:
        np_p = os.path.join(PROJECT_DIR, "outputs", neg_fn)
        if os.path.exists(np_p):
            nim = cv2.imread(np_p)
            if nim is not None:
                all_scenes.append((neg_fn, nim, []))

    print(f"Loaded {len(all_scenes)} total multi-domain scenes for v8.1 Pixel-Segmentation training...", flush=True)

    # ---------------------------------------------------------------------
    # 1. Build Dense Pixel-Grid Semantic Segmentation Dataset (36-D)
    # ---------------------------------------------------------------------
    Xp_list, yp_list = [], []
    mask_inst_X, mask_inst_y = [], []

    for fn, img, objs in all_scenes:
        h, w = img.shape[:2]
        y_grid = build_scene_gt_pixel_label_map(img, objs, grid_n=24)
        Xp_list.append(extract_dense_pixel_grid_features(img, grid_n=24))
        yp_list.append(y_grid)

        # Horizontal flip + photometric + webcam-haze semantic grid augmentations
        n_scene_aug = 4 if (not objs or fn.startswith(("plate_var_", "audit_12", "audit_13", "audit_15", "audit_16", "audit_17", "audit_18", "audit_19", "audit_20", "audit_21", "audit_22", "audit_23", "audit_24", "audit_25", "audit_10", "audit_11", "fullset_"))) else 2
        for k_aug in range(n_scene_aug):
            aug_im = photometric_augment(img, rng)
            if k_aug % 2 == 1 and objs:
                aug_im = webcam_haze_augment(aug_im, rng)
            if rng.random() < 0.5:
                aug_im = cv2.flip(aug_im, 1)
                flipped_objs = [
                    {"class_id": o["class_id"], "bbox": [w - o["bbox"][2], o["bbox"][1], w - o["bbox"][0], o["bbox"][3]]}
                    for o in objs
                ]
                yg_aug = build_scene_gt_pixel_label_map(aug_im, flipped_objs, grid_n=24)
            else:
                yg_aug = y_grid
            Xp_list.append(extract_dense_pixel_grid_features(aug_im, grid_n=24))
            yp_list.append(yg_aug)

        # Also extract mask-isolated instance vectors (background softly attenuated by pixel segmentation mask!)
        for o in objs:
            cid = int(o["class_id"])
            x1, y1, x2, y2 = clip_box(o["bbox"], w, h)
            roi = img[y1:y2, x1:x2]
            if roi.shape[0] < 12 or roi.shape[1] < 12:
                continue
            fg_m = (extract_gt_object_pixel_mask(roi, cid) > 0).astype(np.float32)[:, :, None]
            # Mask-attentive ROI (suppresses clutter outside true pixel segmentation contour!)
            mean_bg = roi.mean(axis=(0, 1), keepdims=True).astype(np.float32)
            masked_roi = (roi.astype(np.float32) * (0.35 + 0.65 * fg_m) + mean_bg * (0.65 * (1.0 - fg_m))).astype(np.uint8)
            mask_inst_X.append(extract_roi_features(masked_roi))
            mask_inst_y.append(cid)
            for _ in range(10 if cid in (1, 3, 4, 5) else 6):
                aug_r = photometric_augment(masked_roi, rng)
                if rng.random() < 0.35:
                    aug_r = add_plastic_glare_overlay(aug_r, rng)
                mask_inst_X.append(extract_roi_features(aug_r))
                mask_inst_y.append(cid)

    Xp = np.vstack(Xp_list).astype(np.float32)
    yp = np.concatenate(yp_list).astype(np.int32)

    # Subsample surplus Background (Class 6) superpixels to keep pixel segmenter sharp, balanced & fast!
    fg_idx = np.where(yp < 6)[0]
    bg_idx = np.where(yp == 6)[0]
    max_bg = min(len(bg_idx), int(len(fg_idx) * 1.45))
    keep_bg = rng.choice(bg_idx, size=max_bg, replace=False)
    keep_all = np.concatenate([fg_idx, keep_bg])
    rng.shuffle(keep_all)
    Xp, yp = Xp[keep_all], yp[keep_all]

    print(
        f"Pixel-Grid Semantic Dataset: Xp={Xp.shape} | "
        + ", ".join(f"C{c}={int((yp==c).sum())}" for c in range(7))
    )
    np.savez_compressed(os.path.join(ROI_DATA_DIR, "pixel_seg_v8.npz"), X=Xp, y=yp)

    Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp, yp, test_size=0.15, random_state=42, stratify=yp)
    pixel_seg_model = HistGradientBoostingClassifier(
        max_iter=135,
        learning_rate=0.085,
        max_depth=8,
        min_samples_leaf=14,
        l2_regularization=1.2,
        random_state=42,
    )
    print("Training 7-Class Dense Pixel Semantic Segmenter (pixel_seg_model)...", flush=True)
    pixel_seg_model.fit(Xp_tr, yp_tr)
    pix_acc = accuracy_score(yp_te, pixel_seg_model.predict(Xp_te))
    print(f"Pixel Semantic Segmenter Hold-Out Accuracy: {pix_acc * 100:.2f}%", flush=True)
    pixel_seg_model.fit(Xp, yp)

    # ---------------------------------------------------------------------
    # 2. Train Mask-Attentive 7-Class Instance Segmentation Classifier (416-D)
    # ---------------------------------------------------------------------
    base_npz = np.load(os.path.join(ROI_DATA_DIR, "roi_features_v6.npz"))
    X_inst = np.vstack([base_npz["X"], np.vstack(mask_inst_X).astype(np.float32)])
    y_inst = np.concatenate([base_npz["y"], np.array(mask_inst_y, dtype=np.int32)])
    print(
        f"Mask-Instance Dataset: X={X_inst.shape} | "
        + ", ".join(f"C{c}={int((y_inst==c).sum())}" for c in range(7))
    )
    np.savez_compressed(os.path.join(ROI_DATA_DIR, "roi_features_v8_1.npz"), X=X_inst, y=y_inst)

    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(X_inst, y_inst, test_size=0.16, random_state=42, stratify=y_inst)
    fast_hgb = HistGradientBoostingClassifier(
        max_iter=260,
        learning_rate=0.075,
        max_depth=9,
        min_samples_leaf=8,
        l2_regularization=1.2,
        random_state=42,
    )
    print("Training v8.1 Mask-Instance Classifier (fast_model)...", flush=True)
    fast_hgb.fit(Xi_tr, yi_tr)
    yi_pred = fast_hgb.predict(Xi_te)
    inst_acc = accuracy_score(yi_te, yi_pred)
    print(f"v8.1 Mask-Instance Hold-Out Accuracy: {inst_acc * 100:.2f}%", flush=True)
    print(classification_report(yi_te, yi_pred, target_names=[CLASS_NAMES[i] for i in range(7)], digits=4), flush=True)
    fast_hgb.fit(X_inst, y_inst)

    bundle = {
        "model_name": "HistGradientBoosting_v8_1_AccuratePixelSegmentation_4Stage30s",
        "pixel_seg_model": pixel_seg_model,
        "fast_model": fast_hgb,
        "best_model": fast_hgb,
        "feature_dim": int(X_inst.shape[1]),
        "pixel_feature_dim": int(Xp.shape[1]),
        "classes": CLASS_NAMES,
        "short_labels": SHORT_LABELS,
        "test_accuracy": float(inst_acc),
        "pixel_seg_accuracy": float(pix_acc),
        "calibration_version": "8.1-accurate-segmentation-4stage-30s",
    }
    joblib.dump(bundle, os.path.join(MODEL_DIR, "wika_ml_detector.joblib"))
    print(f"Saved v8 Segmentation Bundle -> models/wika_ml_detector.joblib in {time.perf_counter() - t_start:.1f}s")

    # Quick stage-speed & polygon-mask verification across all 4 sequential stages!
    print("\n--- v8 Stage-Focused Speed & Polygon-Mask Benchmark ---")
    stage_samples = [
        (1, "Stage 1 (Flow Detector)", os.path.join(AUDIT_DIR, "audit_12_webcam_packed_bag_3parts.jpg")),
        (2, "Stage 2 (Allen in Cover)", os.path.join(AUDIT_DIR, "audit_12_webcam_packed_bag_3parts.jpg")),
        (3, "Stage 3 (WIKA Manual)", os.path.join(PACKED_DIR, "packed_04_back_paddle_manual_1.jpg")),
        (4, "Stage 4 (Front Plate 45-deg)", os.path.join(PACKED_DIR, "plate_var_05.jpg")),
    ]
    for stg, name, spath in stage_samples:
        im_s = cv2.imread(spath)
        t0 = time.perf_counter()
        dets, n_p = detect_objects_in_image(im_s, bundle, active_stage=stg)
        ms = (time.perf_counter() - t0) * 1000.0
        vis_seg = render_segmentation_overlay(im_s, dets)
        cv2.imwrite(os.path.join(SEG_OUT_DIR, f"v8_stage{stg}_{os.path.basename(spath)}"), vis_seg)
        print(
            f"  {name:30s}: {ms:5.1f} ms ({n_p:2d} regions) -> "
            + str([(d["short_label"], round(d["confidence"] * 100, 1), f"{len(d['polygon'])}v", f"{d['mask_area_pct']}%px") for d in dets])
        )


if __name__ == "__main__":
    main()
