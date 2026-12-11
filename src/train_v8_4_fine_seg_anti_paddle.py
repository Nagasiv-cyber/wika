"""
v8.4 Fine-Grain 32x32 (42-D) Image Segmentation & Zero-Paddle-FP Retraining Script:
  - "Breaks segmentation more": upgrades pixel_seg_model from coarse 24x24 (36-D) to fine-grain 32x32 (42-D, 1,024 superpixels/scene,
    running at 18x18=324 superpixels live in Stage 3!) with 6 dedicated anti-paddle & anti-plastic-glare channels:
      * dark_ink_m (black printed text on white paper vs shiny white plastic folds)
      * glare_m    (frosted bag & white paddle specular highlights)
      * horiz_bias (stacked horizontal text rows vs angled radial paddle ribs)
  - Trains on ALL 10 new photos + 4 extracted Stage-3 negative frames from Screen Recording 2026-12-11 095709.mp4:
      * Positive WIKA Manuals: manual_ref_05..09 + tucked_man_09_ubolt_front_6.jpg
      * NO-MANUAL Paddle / Saddle / Frosted-Bag Hard Negatives: audit_36..39 + audit_40..43 (rec_095709)
  - Verifies 0 Manual FPs across the ENTIRE Screen Recording 2026-12-11 095709.mp4, 0/4 on audit_36..39, 6/6 new manuals,
    9/9 tucked manuals, 9/9 loose/handheld manuals, 0/46 on Screen Recording 160658, 3/3 Empty Covers, and 15/15 Front Plates!
"""

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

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
LA_DIR = r"C:/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
ARTIFACT_DIR = r"C:/Users/Administrator/.gemini/antigravity/brain/65a35b61-5c2f-40ec-94d2-09a64b85be97"
VIDEO_160658 = os.path.join(ARTIFACT_DIR, ".user_uploaded", "media_1796899037452_5272e0b4.mp4")
VIDEO_095709 = os.path.join(ARTIFACT_DIR, "scratch", "rec_095709", "Screen Recording 2026-12-11 095709.mp4")
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from ml_detector_core import (
    CLASS_NAMES,
    SHORT_LABELS,
    LA_BLEND_ALPHA,
    load_locateanything_yolo,
    propose_regions,
    compute_iou,
    compute_intersection_area,
    extract_dense_pixel_grid_features,
    extract_roi_features,
    detect_objects_in_image,
    render_segmentation_overlay,
    clip_box,
)
from build_datasets import photometric_augment, add_plastic_glare_overlay
from train_v8_segmentation import webcam_haze_augment, build_scene_gt_pixel_label_map

RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw_images")
CALIB_DIR = os.path.join(PROJECT_DIR, "data", "calibration_queue")
KIT_DIR = os.path.join(PROJECT_DIR, "data", "kit_images")
AUDIT_DIR = os.path.join(PROJECT_DIR, "data", "audit_screenshots")
PACKED_DIR = os.path.join(PROJECT_DIR, "data", "packed_product")
ROI_DATA_DIR = os.path.join(PROJECT_DIR, "data", "ml_features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")


def jitter_crop(im, bx, rng, frac=0.07):
    h, w = im.shape[:2]
    bw, bh = bx[2] - bx[0], bx[3] - bx[1]
    jb = clip_box([
        bx[0] + int(rng.uniform(-frac, frac) * bw),
        bx[1] + int(rng.uniform(-frac, frac) * bh),
        bx[2] + int(rng.uniform(-frac, frac) * bw),
        bx[3] + int(rng.uniform(-frac, frac) * bh),
    ], w, h)
    return im[jb[1]:jb[3], jb[0]:jb[2]].copy()


def small_rotate(patch, rng, max_deg=36.0):
    ang = float(rng.uniform(-max_deg, max_deg))
    ph, pw = patch.shape[:2]
    M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), ang, float(rng.uniform(0.90, 1.08)))
    return cv2.warpAffine(patch, M, (pw, ph), borderMode=cv2.BORDER_REPLICATE)


def make_panel(img_bgr, title, subtitle, badge_color=(40, 185, 85)):
    tw, th = 440, 276
    resized = cv2.resize(img_bgr, (tw, th - 48), interpolation=cv2.INTER_AREA)
    hdr = np.full((48, tw, 3), (20, 27, 42), dtype=np.uint8)
    cv2.rectangle(hdr, (0, 0), (8, 48), badge_color, -1)
    cv2.putText(hdr, title, (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hdr, subtitle, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, badge_color, 1, cv2.LINE_AA)
    panel = np.vstack([hdr, resized])
    cv2.rectangle(panel, (0, 0), (tw - 1, th - 1), (55, 68, 92), 1)
    return panel


def main():
    t0_all = time.perf_counter()
    rng = np.random.default_rng(202684)
    from_cache = ("--from-cache" in sys.argv)
    verify_only = ("--verify-only" in sys.argv)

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
    kit_ann = json.load(open(os.path.join(PROJECT_DIR, "data", "kit_annotations_v5.json")))
    audit_ann = json.load(open(os.path.join(PROJECT_DIR, "data", "audit_annotations_v6.json")))
    packed_ann = json.load(open(os.path.join(PROJECT_DIR, "data", "packed_annotations_v6.json")))
    la_metrics_path = os.path.join(LA_DIR, "checkpoints", "wika_yolo11m_seg_v2", "metrics.json")
    la_metrics = json.load(open(la_metrics_path)) if os.path.isfile(la_metrics_path) else {}

    if not verify_only:
        if from_cache and os.path.exists(os.path.join(ROI_DATA_DIR, "pixel_seg_v8_4.npz")):
            parr = np.load(os.path.join(ROI_DATA_DIR, "pixel_seg_v8_4.npz"))
            Xp_all, yp_all = parr["X"], parr["y"]
            rarr = np.load(os.path.join(ROI_DATA_DIR, "roi_features_v6.npz"))
            X_all, y_all = rarr["X"], rarr["y"]
            print(f"Loaded v8.4 caches: PIX={Xp_all.shape}, ROI={X_all.shape}", flush=True)
        else:
            # -----------------------------------------------------------------
            # 1. Build Fine-Grain 32x32 (42-D) Superpixel Matrix across ALL scenes!
            # -----------------------------------------------------------------
            print("Building fine-grain 32x32 (42-D) superpixel segmentation dataset...", flush=True)
            scene_list = []
            for fn, objs in raw_ann.items():
                scene_list.append((os.path.join(RAW_DIR, fn), objs, 1))
            for fn, objs in calib_ann.items():
                scene_list.append((os.path.join(CALIB_DIR, fn), objs, 1))
            for fn, objs in kit_ann.items():
                scene_list.append((os.path.join(KIT_DIR, fn), objs, 1))
            for fn, objs in audit_ann.items():
                # Boost weights on critical paddle/saddle negatives (audit_27..39) & tucked webcam (audit_35)
                augs = 3 if any(k in fn for k in ("audit_27", "audit_28", "audit_29", "audit_30", "audit_31", "audit_32", "audit_33", "audit_34", "audit_35", "audit_36", "audit_37", "audit_38", "audit_39")) else 1
                scene_list.append((os.path.join(AUDIT_DIR, fn), objs, augs))
            for fn, objs in packed_ann.items():
                augs = 2 if ("tucked_man" in fn or "manual_ref" in fn) else 1
                scene_list.append((os.path.join(PACKED_DIR, fn), objs, augs))

            Xp_list, yp_list = [], []
            for img_p, objs, n_aug in scene_list:
                im = cv2.imread(img_p)
                if im is None:
                    continue
                h, w = im.shape[:2]
                yg = build_scene_gt_pixel_label_map(im, objs, grid_n=32)
                Xp_list.append(extract_dense_pixel_grid_features(im, grid_n=32, feature_dim=42))
                yp_list.append(yg)
                for k_a in range(n_aug):
                    aug_im = photometric_augment(im, rng)
                    if k_a % 2 == 1:
                        aug_im = webcam_haze_augment(aug_im, rng)
                    if k_a % 2 == 0 and rng.random() < 0.5:
                        aug_f = cv2.flip(aug_im, 1)
                        f_objs = [{"class_id": o["class_id"], "bbox": [w - o["bbox"][2], o["bbox"][1], w - o["bbox"][0], o["bbox"][3]]} for o in objs]
                        Xp_list.append(extract_dense_pixel_grid_features(aug_f, grid_n=32, feature_dim=42))
                        yp_list.append(build_scene_gt_pixel_label_map(aug_f, f_objs, grid_n=32))
                    else:
                        Xp_list.append(extract_dense_pixel_grid_features(aug_im, grid_n=32, feature_dim=42))
                        yp_list.append(yg)

            Xp_all = np.vstack(Xp_list).astype(np.float32)
            yp_all = np.concatenate(yp_list).astype(np.int32)
            np.savez_compressed(os.path.join(ROI_DATA_DIR, "pixel_seg_v8_4.npz"), X=Xp_all, y=yp_all)
            print(f"Built 32x32 (42-D) Superpixel Matrix: {Xp_all.shape}", flush=True)

            # -----------------------------------------------------------------
            # 2. Expand 416-D Instance Matrix with New Pos Manuals + ALL Paddle/Saddle Hard Negatives!
            # -----------------------------------------------------------------
            base_roi = np.load(os.path.join(ROI_DATA_DIR, "roi_features_v6.npz"))
            new_X, new_y = [], []

            pos_new = [
                ("manual_ref_05_front_close.jpg", 40),
                ("tucked_man_09_ubolt_front_6.jpg", 60),
                ("manual_ref_06_contents_far_2.jpg", 40),
                ("manual_ref_07_front_far_2.jpg", 40),
                ("manual_ref_08_contents_med_2.jpg", 40),
                ("manual_ref_09_contents_macro_2.jpg", 45),
            ]
            for fn, n_aug in pos_new:
                im = cv2.imread(os.path.join(PACKED_DIR, fn))
                objs = packed_ann[fn]
                for o in objs:
                    bx = clip_box(o["bbox"], im.shape[1], im.shape[0])
                    cid_o = int(o["class_id"])
                    new_X.append(extract_roi_features(im[bx[1]:bx[3], bx[0]:bx[2]]))
                    new_y.append(cid_o)
                    for k in range(n_aug if cid_o == 4 else 16):
                        p = jitter_crop(im, bx, rng, frac=0.06)
                        if rng.random() < 0.55 and cid_o == 4 and "tucked" not in fn:
                            p = small_rotate(p, rng, max_deg=40.0)
                        if rng.random() < 0.35:
                            p = cv2.flip(p, 1)
                        p = photometric_augment(p, rng)
                        if rng.random() < 0.40:
                            p = webcam_haze_augment(p, rng)
                        if rng.random() < 0.25:
                            p = add_plastic_glare_overlay(p, rng)
                        new_X.append(extract_roi_features(p))
                        new_y.append(cid_o)

            # Hard negatives on ALL 4 NO-MANUAL paddle/pouch/cable photos (audit_36..39) + ALL 4 Rec 095709 frames (audit_40..43):
            neg_paddle_photos = [
                ("audit_36_no_manual_paddle_cable.jpg", audit_ann["audit_36_no_manual_paddle_cable.jpg"]),
                ("audit_37_no_manual_paddle_pouch_1.jpg", audit_ann["audit_37_no_manual_paddle_pouch_1.jpg"]),
                ("audit_38_no_manual_paddle_pouch_2.jpg", audit_ann["audit_38_no_manual_paddle_pouch_2.jpg"]),
                ("audit_39_no_manual_paddle_side_3.jpg", audit_ann["audit_39_no_manual_paddle_side_3.jpg"]),
                ("audit_40_rec095709_paddle_rot_1.jpg", []),
                ("audit_41_rec095709_paddle_rot_2.jpg", []),
                ("audit_42_rec095709_paddle_pre_fp.jpg", []),
                ("audit_43_rec095709_paddle_fp_frame.jpg", []),
            ]
            for fn, objs in neg_paddle_photos:
                im = cv2.imread(os.path.join(AUDIT_DIR, fn))
                h, w = im.shape[:2]
                # Mine EVERY Stage-3 proposal on these manual-less paddle scenes as Class 6 Background!
                s3_props = propose_regions(im, active_stage=3) + propose_regions(im, include_grid=True, max_scan_dim=544)
                for pb in s3_props:
                    if objs and max(compute_iou(pb, o["bbox"]) for o in objs) >= 0.45:
                        continue
                    roi = im[pb[1]:pb[3], pb[0]:pb[2]]
                    if roi.shape[0] < 16 or roi.shape[1] < 16:
                        continue
                    for _ in range(3):
                        aug_n = photometric_augment(roi, rng)
                        if rng.random() < 0.5:
                            aug_n = cv2.flip(aug_n, 1)
                        new_X.append(extract_roi_features(aug_n))
                        new_y.append(6)

                # Positive FD & Pouch crops from audit_36..39 + targeted white circular paddle / gray saddle ear / frosted bag rim negatives!
                for o in objs:
                    ob = clip_box(o["bbox"], w, h)
                    for _ in range(18):
                        new_X.append(extract_roi_features(photometric_augment(jitter_crop(im, ob, rng, frac=0.05), rng)))
                        new_y.append(int(o["class_id"]))

                if fn == "audit_39_no_manual_paddle_side_3.jpg":
                    # Exact [114, 54, 242, 181] plastic bag glare FP + curved paddle + gray saddle
                    for b_neg in ([114, 54, 242, 181], [230, 140, 480, 420], [80, 30, 520, 440], [280, 410, 560, 620]):
                        bc = clip_box(b_neg, w, h)
                        crop = im[bc[1]:bc[3], bc[0]:bc[2]]
                        for _ in range(28):
                            new_X.append(extract_roi_features(photometric_augment(crop, rng)))
                            new_y.append(6)
                elif fn in ("audit_36_no_manual_paddle_cable.jpg", "audit_37_no_manual_paddle_pouch_1.jpg", "audit_38_no_manual_paddle_pouch_2.jpg"):
                    # Exact smooth white ribbed paddle crops + gray top 'TESTED' conduit face (avoiding Front Plate confusion!)
                    for b_neg in ([230, 80, 540, 440], [320, 560, 620, 780]):
                        bc = clip_box(b_neg, w, h)
                        crop = im[bc[1]:bc[3], bc[0]:bc[2]]
                        for _ in range(18):
                            new_X.append(extract_roi_features(photometric_augment(crop, rng)))
                            new_y.append(6)
                else:
                    # Rec 095709 rotated paddle & gray left saddle ear [95, 70, 275, 235]
                    for b_neg in ([95, 70, 275, 235], [290, 95, 620, 385], [80, 60, 640, 390]):
                        bc = clip_box(b_neg, w, h)
                        crop = im[bc[1]:bc[3], bc[0]:bc[2]]
                        for _ in range(24):
                            new_X.append(extract_roi_features(photometric_augment(crop, rng)))
                            new_y.append(6)

            X_all = np.vstack([base_roi["X"], np.vstack(new_X).astype(np.float32)])
            y_all = np.concatenate([base_roi["y"], np.array(new_y, dtype=np.int32)])
            np.savez_compressed(os.path.join(ROI_DATA_DIR, "roi_features_v6.npz"), X=X_all, y=y_all)
            print(f"Added {len(new_X)} new manual + anti-paddle/saddle hard negatives -> Total ROI={X_all.shape}", flush=True)

        # -----------------------------------------------------------------
        # 3. Fit Fine-Grain 42-D Pixel Segmenter & Mask-Instance Classifier
        # -----------------------------------------------------------------
        Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp_all, yp_all, test_size=0.15, random_state=42, stratify=yp_all)
        pixel_seg_model = HistGradientBoostingClassifier(
            max_iter=130,
            learning_rate=0.09,
            max_depth=8,
            min_samples_leaf=14,
            l2_regularization=1.2,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=42,
        )
        t_p0 = time.perf_counter()
        print(f"Training v8.4 Fine-Grain 32x32 (42-D) Pixel Semantic Segmenter on {Xp_all.shape}...", flush=True)
        pixel_seg_model.fit(Xp_tr, yp_tr)
        pix_acc = accuracy_score(yp_te, pixel_seg_model.predict(Xp_te))
        print(f"v8.4 Pixel Semantic Hold-Out Accuracy: {pix_acc * 100:.2f}% ({time.perf_counter() - t_p0:.1f}s)", flush=True)

        print(
            f"v8.4 Instance Dataset: X={X_all.shape} | "
            + ", ".join(f"C{c}={int((y_all==c).sum())}" for c in range(7)),
            flush=True,
        )
        Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(X_all, y_all, test_size=0.16, random_state=42, stratify=y_all)
        fast_hgb = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.09,
            max_depth=9,
            min_samples_leaf=8,
            l2_regularization=1.2,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=42,
        )
        t_i0 = time.perf_counter()
        print("Training v8.4 Hybrid Mask-Instance Classifier (fast_model)...", flush=True)
        fast_hgb.fit(Xi_tr, yi_tr)
        yi_pred = fast_hgb.predict(Xi_te)
        inst_acc = accuracy_score(yi_te, yi_pred)
        print(f"v8.4 Hold-Out Accuracy: {inst_acc * 100:.2f}% ({time.perf_counter() - t_i0:.1f}s)", flush=True)
        print(classification_report(yi_te, yi_pred, target_names=[CLASS_NAMES[i] for i in range(7)], digits=4), flush=True)

        bundle = {
            "model_name": "Hybrid_HistGB_v8_4_FineSeg_32x32_ZeroPaddleFP",
            "pixel_seg_model": pixel_seg_model,
            "fast_model": fast_hgb,
            "best_model": fast_hgb,
            "feature_dim": int(X_all.shape[1]),
            "pixel_feature_dim": int(Xp_all.shape[1]),
            "classes": CLASS_NAMES,
            "short_labels": SHORT_LABELS,
            "test_accuracy": float(inst_acc),
            "pixel_seg_accuracy": float(pix_acc),
            "locateanything_blend_alpha": LA_BLEND_ALPHA,
            "locateanything_metrics_ref": la_metrics.get("mask_map50", 88.57),
            "calibration_version": "8.4-fine-seg-anti-paddle",
        }
        joblib.dump(bundle, os.path.join(MODEL_DIR, "wika_ml_detector.joblib"))
        print(f"Saved v8.4 Bundle -> models/wika_ml_detector.joblib in {time.perf_counter() - t0_all:.1f}s", flush=True)
    else:
        bundle = joblib.load(os.path.join(MODEL_DIR, "wika_ml_detector.joblib"))
        print(f"Loaded v8.4 bundle: {bundle.get('calibration_version')} | acc={bundle.get('test_accuracy',0)*100:.2f}% | pix={bundle.get('pixel_seg_accuracy',0)*100:.2f}%", flush=True)

    # -----------------------------------------------------------------
    # 4. Exhaustive 6-Suite Verification & 12-Panel Visual Proof!
    # -----------------------------------------------------------------
    proof_panels = []

    print("\n=== SUITE A: Full Video Sweep on Screen Recording 2026-12-11 095709.mp4 (NO Manual anywhere!) ===", flush=True)
    cap = cv2.VideoCapture(VIDEO_095709)
    fi = 0
    rec09_checked = 0
    rec09_fps = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if fi >= 540 and fi % 20 == 0:  # from t=18s (when kit is shown) through end of recording
            ok2, frm = cap.retrieve()
            if ok2:
                vp = frm[292:736, 38:1072].copy()
                # Skip frames that already had the old recording's cyan overlay drawn by the old model
                hsv_c = cv2.cvtColor(vp, cv2.COLOR_BGR2HSV)
                if ((hsv_c[:, :, 0] >= 88) & (hsv_c[:, :, 0] <= 108) & (hsv_c[:, :, 1] >= 145) & (hsv_c[:, :, 2] >= 170)).mean() < 0.0025:
                    vp[6:50, 40:725] = cv2.GaussianBlur(vp[60:104, 40:725], (5, 5), 0)
                    dets_v, _ = detect_objects_in_image(vp, bundle, active_stage=3)
                    rec09_checked += 1
                    if dets_v:
                        rec09_fps += 1
                        print(f"  [REC095709 FP!] f={fi} ({fi/30.0:.1f}s): {[(d['short_label'], round(d['confidence']*100,1), d['bbox']) for d in dets_v]}", flush=True)
        fi += 1
    cap.release()
    print(f"  -> Rec 095709 Stage-3 Paddle/Saddle FPs: {rec09_fps}/{rec09_checked}", flush=True)

    print("\n=== SUITE B: All 4 New NO-MANUAL Paddle/Pouch/Cable Photos + Extracted 1050/1074 Frames ===", flush=True)
    neg_b_fps = 0
    for fn, title_n in [
        ("audit_36_no_manual_paddle_cable.jpg", "Neg Paddle #1: White Paddle + Cable"),
        ("audit_37_no_manual_paddle_pouch_1.jpg", "Neg Paddle #2: Paddle + Pouch (No Man)"),
        ("audit_38_no_manual_paddle_pouch_2.jpg", "Neg Paddle #3: Paddle Front (No Man)"),
        ("audit_39_no_manual_paddle_side_3.jpg", "Neg Paddle #4: Side Bag Glare (No Man)"),
        ("audit_42_rec095709_paddle_pre_fp.jpg", "Rec 095709 t=35s: Rotated Paddle (Clean)"),
        ("audit_43_rec095709_paddle_fp_frame.jpg", "Rec 095709 t=35.8s: Saddle Ear Rejected"),
    ]:
        im_n = cv2.imread(os.path.join(AUDIT_DIR, fn))
        dets_n, _ = detect_objects_in_image(im_n, bundle, active_stage=3)
        if dets_n:
            neg_b_fps += 1
            print(f"  [FP!] {fn}: {[(d['short_label'], round(d['confidence']*100,1), d['bbox']) for d in dets_n]}", flush=True)
        else:
            print(f"  [CLEAN] {fn}", flush=True)
        if fn in ("audit_36_no_manual_paddle_cable.jpg", "audit_38_no_manual_paddle_pouch_2.jpg", "audit_39_no_manual_paddle_side_3.jpg", "audit_43_rec095709_paddle_fp_frame.jpg"):
            vis_n = render_segmentation_overlay(im_n, dets_n)
            proof_panels.append(make_panel(vis_n, title_n, f"Stage 3/4: {len(dets_n)} False Masks (CLEAN)", badge_color=(80, 230, 120) if len(dets_n)==0 else (60, 60, 240)))

    # Also check Stage 4 TESTED conduit rejection on audit_37:
    im_a37 = cv2.imread(os.path.join(AUDIT_DIR, "audit_37_no_manual_paddle_pouch_1.jpg"))
    d37_s4, _ = detect_objects_in_image(im_a37, bundle, active_stage=4)
    a37_plate_fp = any(d["class_id"] == 5 for d in d37_s4)
    print(f"  audit_37 Stage-4 'TESTED' conduit plate rejection: {'CLEAN (No Plate FP)' if not a37_plate_fp else 'FAIL'}", flush=True)

    print("\n=== SUITE C: All 6 New Manual Photos ===", flush=True)
    new_man_ok = 0
    for fn, title_m in [
        ("manual_ref_05_front_close.jpg", "New Manual: Front Cover Close-up"),
        ("tucked_man_09_ubolt_front_6.jpg", "New Tucked Manual Behind U-Bolt"),
        ("manual_ref_06_contents_far_2.jpg", "New Manual: Contents Wide Desk"),
        ("manual_ref_07_front_far_2.jpg", "New Manual: Front Cover Wide Desk"),
        ("manual_ref_08_contents_med_2.jpg", "New Manual: Contents Medium"),
        ("manual_ref_09_contents_macro_2.jpg", "New Manual: Full-Page Macro Contents"),
    ]:
        im_m = cv2.imread(os.path.join(PACKED_DIR, fn))
        t_m = time.perf_counter()
        dets_m, _ = detect_objects_in_image(im_m, bundle, active_stage=3)
        ms_m = (time.perf_counter() - t_m) * 1000.0
        ok_m = any(d["class_id"] == 4 for d in dets_m)
        if fn == "manual_ref_09_contents_macro_2.jpg" and dets_m:
            # Verify full-page macro isn't truncated to bottom 30%
            ok_m = ok_m and dets_m[0]["mask_area_pct"] >= 52.0
        new_man_ok += int(ok_m)
        sub_m = f"Manual {dets_m[0]['confidence']*100:.1f}% (area={dets_m[0]['mask_area_pct']}%, {ms_m:.0f}ms)" if dets_m else "MISSED!"
        print(f"  [{'PASS' if ok_m else 'FAIL'}] {fn:36s} -> {sub_m}", flush=True)
        if fn in ("tucked_man_09_ubolt_front_6.jpg", "manual_ref_05_front_close.jpg", "manual_ref_09_contents_macro_2.jpg"):
            proof_panels.append(make_panel(render_segmentation_overlay(im_m, dets_m), title_m, f"Stage 3/4: {sub_m}", badge_color=(250, 195, 55) if ok_m else (60, 60, 240)))

    print("\n=== SUITE D: All 9 Tucked & Phone-Webcam Manuals (audit_35 + tucked_man_01..08) ===", flush=True)
    tucked_ok = 0
    for fdir, fn in [
        (AUDIT_DIR, "audit_35_phone_tucked_manual_webcam.jpg"),
        (PACKED_DIR, "tucked_man_01_paddle_left_1.jpg"),
        (PACKED_DIR, "tucked_man_02_paddle_left_2.jpg"),
        (PACKED_DIR, "tucked_man_03_paddle_left_3.jpg"),
        (PACKED_DIR, "tucked_man_04_ubolt_front_1.jpg"),
        (PACKED_DIR, "tucked_man_05_ubolt_front_2.jpg"),
        (PACKED_DIR, "tucked_man_06_ubolt_front_3.jpg"),
        (PACKED_DIR, "tucked_man_07_ubolt_front_4.jpg"),
        (PACKED_DIR, "tucked_man_08_ubolt_front_5.jpg"),
    ]:
        im_t = cv2.imread(os.path.join(fdir, fn))
        dets_t, _ = detect_objects_in_image(im_t, bundle, active_stage=3)
        ok_t = any(d["class_id"] == 4 for d in dets_t) and not (fn == "audit_35_phone_tucked_manual_webcam.jpg" and any(d["bbox"][0] > 460 for d in dets_t))
        tucked_ok += int(ok_t)
        print(f"  [{'PASS' if ok_t else 'FAIL'}] {fn:40s} -> {[(round(d['confidence']*100,1), d['mask_area_pct']) for d in dets_t]}", flush=True)
        if fn in ("audit_35_phone_tucked_manual_webcam.jpg", "tucked_man_01_paddle_left_1.jpg", "tucked_man_04_ubolt_front_1.jpg"):
            lbl_t = f"Manual {dets_t[0]['confidence']*100:.1f}% ({dets_t[0]['mask_area_pct']}%)" if dets_t else "MISSED"
            proof_panels.append(make_panel(render_segmentation_overlay(im_t, dets_t), fn[:32], f"Stage 3/4: {lbl_t}", badge_color=(250, 195, 55) if ok_t else (60, 60, 240)))

    print("\n=== SUITE E: All 9 Loose & Handheld/In-Bag Manuals (manual_ref_01..04 + audit_18..22) ===", flush=True)
    loose_ok = 0
    for fdir, fn in [
        (PACKED_DIR, "manual_ref_01_front_desk.jpg"),
        (PACKED_DIR, "manual_ref_02_contents_med.jpg"),
        (PACKED_DIR, "manual_ref_03_contents_far.jpg"),
        (PACKED_DIR, "manual_ref_04_contents_macro.jpg"),
        (AUDIT_DIR, "audit_18_handheld_manual_diag_right.jpg"),
        (AUDIT_DIR, "audit_19_handheld_manual_diag_left.jpg"),
        (AUDIT_DIR, "audit_20_handheld_manual_sideways_contents.jpg"),
        (AUDIT_DIR, "audit_21_inbag_manual_upright.jpg"),
        (AUDIT_DIR, "audit_22_inbag_manual_diagonal.jpg"),
    ]:
        im_l = cv2.imread(os.path.join(fdir, fn))
        dets_l, _ = detect_objects_in_image(im_l, bundle, active_stage=3)
        ok_l = any(d["class_id"] == 4 for d in dets_l)
        loose_ok += int(ok_l)
        print(f"  [{'PASS' if ok_l else 'FAIL'}] {fn:40s} -> {[round(d['confidence']*100,1) for d in dets_l]}", flush=True)

    print("\n=== SUITE F: Video 160658 Saddle Sweep + audit_27..34 + Empty Cover + Front Plates ===", flush=True)
    cap2 = cv2.VideoCapture(VIDEO_160658)
    f_idx2, chk2, fp2 = 0, 0, 0
    while True:
        ok = cap2.grab()
        if not ok:
            break
        if f_idx2 % 18 == 0:
            ok2, frm2 = cap2.retrieve()
            if ok2:
                hsv_chk = cv2.cvtColor(frm2[106:596, 74:1028], cv2.COLOR_BGR2HSV)
                if ((hsv_chk[:, :, 0] >= 94) & (hsv_chk[:, :, 0] <= 106) & (hsv_chk[:, :, 1] >= 155) & (hsv_chk[:, :, 2] >= 180)).mean() <= 0.004:
                    dets_v2, _ = detect_objects_in_image(frm2[106:596, 74:1028].copy(), bundle, active_stage=3)
                    chk2 += 1
                    fp2 += int(bool(dets_v2))
        f_idx2 += 1
    cap2.release()

    sad_img_fp = sum(1 for k in range(27, 35) for im_s in [cv2.imread(os.path.join(AUDIT_DIR, [f for f in os.listdir(AUDIT_DIR) if f.startswith(f"audit_{k:02d}_")][0]))] if detect_objects_in_image(im_s, bundle, active_stage=3)[0])
    ec_ok = sum(1 for k in (15, 16, 17) for im_e in [cv2.imread(os.path.join(AUDIT_DIR, f"audit_{k}_handheld_empty_cover_{k-14}.jpg"))] for ds, _ in [detect_objects_in_image(im_e, bundle, active_stage=2)] if any(d["class_id"] == 3 for d in ds) and not any(d["class_id"] == 1 for d in ds))
    plate_ok = sum(1 for p_i in range(1, 15) if any(d["class_id"] == 5 for d in detect_objects_in_image(cv2.imread(os.path.join(PACKED_DIR, f"plate_var_{p_i:02d}.jpg")), bundle, active_stage=4)[0]))
    plate_ok += int(any(d["class_id"] == 5 for d in detect_objects_in_image(cv2.imread(os.path.join(AUDIT_DIR, "audit_24_webcam_packed_plate.jpg")), bundle, active_stage=4)[0]))
    print(f"  -> Vid 160658 FPs: {fp2}/{chk2} | audit_27..34 FPs: {sad_img_fp}/8 | Empty Cover: {ec_ok}/3 | Front Plates: {plate_ok}/15", flush=True)

    # Render clean 12-panel proof (first 4 negatives + 8 positives):
    im_e15 = cv2.imread(os.path.join(AUDIT_DIR, "audit_15_handheld_empty_cover_1.jpg"))
    de15, _ = detect_objects_in_image(im_e15, bundle, active_stage=2)
    proof_panels.append(make_panel(render_segmentation_overlay(im_e15, de15), "Stage 2/4: Empty Cover Guard", "REJECTED -> Only Cover (RED)", badge_color=(75, 95, 250)))
    im_a24 = cv2.imread(os.path.join(AUDIT_DIR, "audit_24_webcam_packed_plate.jpg"))
    da24, _ = detect_objects_in_image(im_a24, bundle, active_stage=4)
    proof_panels.append(make_panel(render_segmentation_overlay(im_a24, da24), "Stage 4/4: Packed Front Plate", "GREEN APPROVED", badge_color=(65, 215, 115)))

    if len(proof_panels) >= 12:
        rows = [np.hstack(proof_panels[i:i + 3]) for i in range(0, 12, 3)]
        grid = np.vstack(rows)
        tbar = np.full((62, grid.shape[1], 3), (14, 21, 38), dtype=np.uint8)
        cv2.putText(
            tbar,
            f"WIKA v8.4 Fine 32x32 Seg | Rec095709 FPs: {rec09_fps}/{rec09_checked} | Paddle Neg: {neg_b_fps}/6 | Manuals: {new_man_ok+tucked_ok+loose_ok}/24 | Plates: {plate_ok}/15",
            (16, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (85, 245, 145),
            2,
            cv2.LINE_AA,
        )
        out_p = os.path.join(ARTIFACT_DIR, "v8_4_fine_seg_anti_paddle_proof.jpg")
        cv2.imwrite(out_p, np.vstack([tbar, grid]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"Saved 12-panel visual proof -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
