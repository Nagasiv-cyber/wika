"""
v4 3-Class Ultra-Fast Training & Verification Script:
  - Class 0: Fire Sprinkler Flow Detector
  - Class 1: Allen Key (bare, inside clear/white/yellow cover, partially behind yellow sticker, rotated, 3D)
  - Class 2: WIKA Manual (Front Cover & Back Contents Booklet at close/medium/far distances & rotations)
  - Class 3: Background / Hard Negative (Empty cover bags #7/#8, loose black zip-tie #9, faces, office clock/extinguisher)

Uses pure compiled C++ HistGradientBoostingClassifier as `fast_model` for ~25-45 ms CPU inference!
"""

import os
import sys
import json
import time
import joblib
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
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
SYNTH_DIR = os.path.join(PROJECT_DIR, "data", "synthetic_multi_object")
ROI_DATA_DIR = os.path.join(PROJECT_DIR, "data", "ml_features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
DET_V4_DIR = os.path.join(PROJECT_DIR, "outputs", "detections_v4")
os.makedirs(DET_V4_DIR, exist_ok=True)


def draw_dets_v4(img_bgr, dets):
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    thick = max(3, int(round(min(h, w) / 190.0)))
    fscale = max(0.58, min(h, w) / 1050.0)
    palette = {
        0: ((40, 215, 50), (25, 145, 30)),    # Green: Flow Detector
        1: ((0, 165, 255), (0, 115, 210)),    # Amber: Allen Key
        2: ((245, 185, 35), (185, 110, 15)),  # Cyan-Blue: Manual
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


def main():
    rng = np.random.default_rng(2026)

    with open(os.path.join(PROJECT_DIR, "data", "annotations.json"), "r") as f:
        raw_ann = json.load(f)["annotations"]
    with open(os.path.join(PROJECT_DIR, "data", "kit_annotations.json"), "r") as f:
        kit_ann = json.load(f)

    calib_ann = {
        "calib_01_bag_screen_glare.jpg": [{"class_id": 1, "label": "allen_key", "bbox": [9, 272, 314, 360]}],
        "calib_02_diagonal_allen_phone.jpg": [{"class_id": 1, "label": "allen_key", "bbox": [242, 168, 420, 502]}],
        "calib_03_3d_perspective_allen_phone.jpg": [{"class_id": 1, "label": "allen_key", "bbox": [165, 240, 514, 512]}],
    }

    raw_imgs = {fn: cv2.imread(os.path.join(RAW_DIR, fn)) for fn in raw_ann}
    calib_imgs = {fn: cv2.imread(os.path.join(CALIB_DIR, fn)) for fn in calib_ann}
    kit_imgs = {fn: cv2.imread(os.path.join(KIT_DIR, fn)) for fn in kit_ann}

    audit_ann_path = os.path.join(PROJECT_DIR, "data", "audit_annotations.json")
    audit_ann = json.load(open(audit_ann_path, "r")) if os.path.exists(audit_ann_path) else {}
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

    # 1. Extract Ground-Truth Positives, Augmentations & Mined Hard Negatives Across All 27 Real Photos!
    for fn, img, objs in all_scenes:
        h, w = img.shape[:2]

        for obj in objs:
            cid = obj["class_id"]  # 0=Flow Detector, 1=Allen Key, 2=Manual
            gx1, gy1, gx2, gy2 = obj["bbox"]
            gw, gh = gx2 - gx1, gy2 - gy1
            gt_crop = img[gy1:gy2, gx1:gx2]
            X_list.append(extract_roi_features(gt_crop))
            y_list.append(cid)

            n_aug = 36 if cid == 0 else (45 if cid == 1 else 130)  # 4 manual scenes * 130 = ~520 manual samples!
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

                if cid == 1:
                    if rng.random() < 0.5:
                        patch = cv2.flip(patch, 1)
                    rot = int(rng.integers(0, 4))
                    if rot == 1:
                        patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
                    elif rot == 2:
                        patch = cv2.rotate(patch, cv2.ROTATE_180)
                    elif rot == 3:
                        patch = cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    if rng.random() < 0.25:
                        patch = overexpose_augment(patch, rng)
                    elif rng.random() < 0.30:
                        patch = add_plastic_glare_overlay(patch, rng)
                elif cid == 2:
                    # Manual can be held upright, upside down, tilted, landscape, or half-clipped at webcam edge!
                    rot = int(rng.integers(0, 4))
                    if rot == 1:
                        patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
                    elif rot == 2:
                        patch = cv2.rotate(patch, cv2.ROTATE_180)
                    elif rot == 3:
                        patch = cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    # Simulate half-clipped manual entering top/bottom/side of webcam frame
                    if rng.random() < 0.35 and patch.shape[0] > 60:
                        patch = patch[:int(patch.shape[0] * rng.uniform(0.50, 0.80)), :]
                    if rng.random() < 0.45:
                        patch = cv2.GaussianBlur(patch, (5, 5), 1.4)  # realistic laptop webcam softness
                    if rng.random() < 0.35:
                        ang = float(rng.uniform(-18.0, 18.0))
                        ph_c, pw_c = patch.shape[:2]
                        M_m = cv2.getRotationMatrix2D((pw_c/2, ph_c/2), ang, 1.0)
                        patch = cv2.warpAffine(patch, M_m, (pw_c, ph_c), borderMode=cv2.BORDER_REPLICATE)
                else:
                    if rng.random() < 0.5:
                        patch = cv2.flip(patch, 1)

                X_list.append(extract_roi_features(photometric_augment(patch, rng)))
                y_list.append(cid)

        # Mine proposals: if objs is empty (kit_07 empty white bag, kit_08 empty yellow bag, kit_09 loose zip-tie!),
        # EVERY single proposal is a high-value Hard Negative (Class 3)!
        props = propose_regions(img, include_grid=True, max_scan_dim=576)
        for pbox in props:
            roi = img[pbox[1]:pbox[3], pbox[0]:pbox[2]]
            if not objs:
                X_list.append(extract_roi_features(roi))
                y_list.append(3)
                # Extra augmentations on empty covers & loose zip-tie hard negatives!
                for _ in range(4):
                    aug_neg = photometric_augment(roi, rng)
                    if rng.random() < 0.5:
                        aug_neg = cv2.rotate(aug_neg, cv2.ROTATE_90_CLOCKWISE)
                    X_list.append(extract_roi_features(aug_neg))
                    y_list.append(3)
            else:
                best_iou, best_cid = max((compute_iou(pbox, o["bbox"]), o["class_id"]) for o in objs)
                if best_iou >= 0.65:
                    X_list.append(extract_roi_features(roi))
                    y_list.append(best_cid)
                elif best_iou < 0.22:
                    X_list.append(extract_roi_features(roi))
                    y_list.append(3)

    # 2. Explicit Targeted Hard-Negative Crops for Empty Covers, White Sticker Back, Yellow CAUTION Sticker, & Zip-Ties!
    k7 = kit_imgs["kit_07_empty_cover_white_NEG.jpg"]
    k8 = kit_imgs["kit_08_empty_cover_yellow_NEG.jpg"]
    k9 = kit_imgs["kit_09_only_black_ziptie_NEG.jpg"]
    targeted_negs = [
        k7[170:655, 120:630],  # full empty cover with white back
        k7[315:525, 190:545],  # blank white sticker back inside empty cover (must NEVER be Manual or Allen Key!)
        k8[130:605, 145:650],  # full empty cover with yellow CAUTION sticker
        k8[265:470, 230:578],  # yellow CAUTION sticker alone
        k9[280:455, 185:605],  # loose black zip-tie alone
        k9[240:500, 150:640],  # loose black zip-tie wider crop
    ]
    if "audit_02_full_table_5items.jpg" in audit_imgs:
        a2 = audit_imgs["audit_02_full_table_5items.jpg"]
        targeted_negs.extend([
            a2[180:460, 0:68],     # left aluminum desk edge trim (false positive from audit_02!)
            a2[200:360, 710:760],  # vertical black zip-tie above right bag
            a2[365:440, 435:585],  # small overhead yellow CAUTION sticker alone
            a2[360:435, 665:808],  # right overhead yellow CAUTION sticker alone
        ])
    for hcrop in targeted_negs:
        for _ in range(28):
            aug_n = photometric_augment(hcrop, rng)
            rot = int(rng.integers(0, 4))
            if rot == 1:
                aug_n = cv2.rotate(aug_n, cv2.ROTATE_90_CLOCKWISE)
            elif rot == 2:
                aug_n = cv2.rotate(aug_n, cv2.ROTATE_180)
            elif rot == 3:
                aug_n = cv2.rotate(aug_n, cv2.ROTATE_90_COUNTERCLOCKWISE)
            X_list.append(extract_roi_features(aug_n))
            y_list.append(3)

    # 3. 360-Deg & 3D-Perspective Allen Key Composites + Flow Detector Composites
    ak_templates = [
        extract_clean_allen_rgba(),
        extract_white_card_rgba(os.path.join(CALIB_DIR, "calib_02_diagonal_allen_phone.jpg"), [242, 168, 420, 502]),
        extract_white_card_rgba(os.path.join(CALIB_DIR, "calib_03_3d_perspective_allen_phone.jpg"), [165, 240, 514, 512]),
    ]
    fd_fg, fd_alpha = extract_clean_fd_rgba()
    bgs = sample_clean_backgrounds(raw_imgs, raw_ann, n_patches=45, size=(360, 360), rng=rng)
    # Also sample real wood-grain backgrounds from kit_09/10/11!
    for kfn in ["kit_09_only_black_ziptie_NEG.jpg", "kit_10_bare_allen_key_right.jpg", "kit_14_manual_contents_far.jpg"]:
        kim = kit_imgs[kfn]
        bgs.append(cv2.resize(kim[650:990, 50:700], (360, 360)))
        bgs.append(cv2.resize(kim[15:240, 50:700], (360, 360)))
    for col in [(252, 252, 252), (245, 165, 25), (42, 44, 50)]:
        for _ in range(5):
            bgs.append(np.full((360, 360, 3), col, dtype=np.uint8))

    for i in range(360):
        base_fg, base_al = ak_templates[i % len(ak_templates)]
        w_fg, w_al = random_rotate_and_3d_shear_rgba(base_fg, base_al, rng)
        bg = bgs[int(rng.integers(0, len(bgs)))].copy()
        fh, fw = w_fg.shape[:2]
        px, py = max(3, int(rng.uniform(0.02, 0.10) * fw)), max(3, int(rng.uniform(0.02, 0.10) * fh))
        canvas = cv2.resize(bg, (fw + 2 * px, fh + 2 * py))
        rbg = canvas[py:py+fh, px:px+fw].astype(np.float32)
        canvas[py:py+fh, px:px+fw] = (w_fg.astype(np.float32) * w_al[:, :, None] + rbg * (1.0 - w_al[:, :, None])).astype(np.uint8)
        if rng.random() < 0.30:
            canvas = add_plastic_glare_overlay(canvas, rng)
        canvas = overexpose_augment(canvas, rng) if rng.random() < 0.22 else photometric_augment(canvas, rng)
        X_list.append(extract_roi_features(canvas))
        y_list.append(1)

    for _ in range(120):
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

    # 4. Webcam Face/Room & Office Clock/Fire-Extinguisher Hard Negatives
    for neg_img_name in ["cleaned_webcam_test.jpg", "cleaned_office_test.jpg"]:
        neg_p = os.path.join(PROJECT_DIR, "outputs", neg_img_name)
        if os.path.exists(neg_p):
            nim = cv2.imread(neg_p)
            for pb in propose_regions(nim, include_grid=True, max_scan_dim=576):
                crop = nim[pb[1]:pb[3], pb[0]:pb[2]]
                X_list.append(extract_roi_features(crop))
                y_list.append(3)
                X_list.append(extract_roi_features(photometric_augment(crop, rng)))
                y_list.append(3)

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int32)
    np.savez_compressed(os.path.join(ROI_DATA_DIR, "roi_features_v4.npz"), X=X, y=y)
    print(
        f"Built v4 396-D 4-Class Dataset: {len(y)} samples "
        f"(FD={int((y==0).sum())}, AK={int((y==1).sum())}, Manual={int((y==2).sum())}, HardNeg={int((y==3).sum())})"
    )

    # 5. Train Pure Compiled C++ HistGradientBoosting as Primary Real-Time Engine (~1 ms inference!)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    hgb_eval = HistGradientBoostingClassifier(
        max_leaf_nodes=35,
        max_iter=210,
        learning_rate=0.08,
        l2_regularization=1.2,
        class_weight="balanced",
        random_state=42,
    )
    hgb_eval.fit(X_train, y_train)
    y_pred = hgb_eval.predict(X_test)
    print(f"\nv4 Ultra-Fast C++ HistGradientBoosting Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(
        y_test, y_pred,
        target_names=["Flow Detector", "Allen Key", "WIKA Manual", "Background/Hard-Neg"],
        digits=4,
    ))

    # Refit on 100% dataset for production deployment
    hgb_prod = HistGradientBoostingClassifier(
        max_leaf_nodes=35,
        max_iter=210,
        learning_rate=0.08,
        l2_regularization=1.2,
        class_weight="balanced",
        random_state=42,
    )
    hgb_prod.fit(X, y)

    bundle = {
        "fast_model": hgb_prod,
        "best_model": hgb_prod,
        "class_names": CLASS_NAMES,
        "short_labels": SHORT_LABELS,
        "feature_dim": 396,
        "version": "4.0-ultrafast-3class-kit",
    }
    save_path = os.path.join(MODEL_DIR, "wika_ml_detector.joblib")
    joblib.dump(bundle, save_path)
    print("Saved v4 ultra-fast 3-class model bundle:", save_path)

    # 6. Benchmark End-to-End Speed & Accuracy Across All 15 Kit Photos + Multi-Object + Office/Face Negatives!
    print("\n=== v4 Ultra-Fast 3-Class Benchmark (All 15 New Kit Photos + Previous Suites) ===")
    _ = detect_objects_in_image(kit_imgs["kit_01_allen_in_cover_white_diag.jpg"], bundle)  # warmup

    all_latencies = []
    for fn, gt_objs in kit_ann.items():
        im = kit_imgs[fn]
        t0 = time.perf_counter()
        dets, n_ev = detect_objects_in_image(im, bundle)
        ms = (time.perf_counter() - t0) * 1000.0
        all_latencies.append(ms)
        cv2.imwrite(os.path.join(DET_V4_DIR, f"v4_{fn}"), draw_dets_v4(im, dets))
        dstr = ", ".join([f"{d['short_label']}({d['confidence']*100:.1f}%)" for d in dets]) or "CLEAN (0 detections)"
        print(f"  [{fn:39s}] {ms:5.1f} ms | GT={len(gt_objs)} Det={len(dets)} -> {dstr}")

    extra_checks = [
        ("office_room_NEG", cv2.imread(os.path.join(PROJECT_DIR, "outputs", "cleaned_office_test.jpg")), 0),
        ("webcam_face_NEG", cv2.imread(os.path.join(PROJECT_DIR, "outputs", "cleaned_webcam_test.jpg")), 0),
        ("calib_02_diagonal_allen", calib_imgs["calib_02_diagonal_allen_phone.jpg"], 1),
        ("calib_03_3d_allen", calib_imgs["calib_03_3d_perspective_allen_phone.jpg"], 1),
        ("scene_03_fsfd_board", raw_imgs["scene_03_fsfd_board_1.jpg"], 1),
        ("scene_05_fsfd4_closeup", raw_imgs["scene_05_fsfd4_closeup.jpg"], 2),
        ("multi_01_fd_and_allen", cv2.imread(os.path.join(SYNTH_DIR, "multi_01_workbench_both.jpg")), 2),
    ]
    for name, im, gt_c in extra_checks:
        t0 = time.perf_counter()
        dets, _ = detect_objects_in_image(im, bundle)
        ms = (time.perf_counter() - t0) * 1000.0
        all_latencies.append(ms)
        dstr = ", ".join([f"{d['short_label']}({d['confidence']*100:.1f}%)" for d in dets]) or "CLEAN (0 detections)"
        print(f"  [{name:39s}] {ms:5.1f} ms | GT={gt_c} Det={len(dets)} -> {dstr}")

    # Create a Synthetic 3-Item Complete Kit Scene (Flow Detector + Allen Key + WIKA Manual all in 1 frame!)
    kit_table = kit_imgs["kit_15_manual_front_cover.jpg"].copy()  # Manual at [218, 350, 525, 712]
    # Paste Flow Detector top-left [45..265, 35..315] and Bare Allen Key bottom [135..635, 765..915]
    fd_crop = cv2.resize(raw_imgs["scene_05_fsfd4_closeup.jpg"][52:708, 168:635], (210, 275))
    kit_table[35:35+275, 35:35+210] = fd_crop
    ak_bare_strip = kit_imgs["kit_10_bare_allen_key_right.jpg"][355:530, 140:615]
    kit_table[765:765+175, 140:140+475] = ak_bare_strip
    cv2.imwrite(os.path.join(SYNTH_DIR, "multi_03_full_3item_kit.jpg"), kit_table)

    t0 = time.perf_counter()
    dets_full, _ = detect_objects_in_image(kit_table, bundle)
    ms_full = (time.perf_counter() - t0) * 1000.0
    cv2.imwrite(os.path.join(DET_V4_DIR, "v4_multi_03_full_3item_kit.jpg"), draw_dets_v4(kit_table, dets_full))
    dstr_full = ", ".join([f"{d['short_label']}({d['confidence']*100:.1f}%)" for d in dets_full])
    print(f"  [{'multi_03_full_3item_kit.jpg':39s}] {ms_full:5.1f} ms | GT=3 Det={len(dets_full)} -> {dstr_full}")
    for fn, im_a in audit_imgs.items():
        t0 = time.perf_counter()
        dets_a, _ = detect_objects_in_image(im_a, bundle)
        ms_a = (time.perf_counter() - t0) * 1000.0
        cv2.imwrite(os.path.join(DET_V4_DIR, f"v4_{fn}"), draw_dets_v4(im_a, dets_a))
        dstr_a = ", ".join([f"{d['short_label']}({d['confidence']*100:.1f}%)" for d in dets_a]) or "CLEAN"
        print(f"  [AUDIT {fn:33s}] {ms_a:5.1f} ms | GT={len(audit_ann[fn])} Det={len(dets_a)} -> {dstr_a}")

    print(f"\n>>> Median End-to-End Frame Inference Latency: {np.median(all_latencies):.1f} ms (~{1000.0/np.median(all_latencies):.1f} FPS)! <<<")


if __name__ == "__main__":
    main()
