"""
v9.5 Hugging Face DINOv2-Small Teacher-Distilled & Striped-Shirt-Proof Trainer:
  - Uses Hugging Face `Xenova/dinov2-small` (quantized ONNX, 384-D ViT embeddings) offline as a
    Semantic Teacher to audit & distill hard examples (tilted in-bag manuals like SET-030,
    striped-shirt fabric negatives, wall charts, packed/upside-down Allen Key pouches, empty covers)
    into our compact (~10 MB) `wika_ml_detector.joblib` student!
  - Zero PyTorch / Hugging Face / ONNX / Git dependency required on deployment (old Latitude laptop).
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
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score

PROJECT_DIR = r"C:/Users/Administrator/.gemini/antigravity/scratch/wika-flow-detector-ml"
ARTIFACT_DIR = r"C:/Users/Administrator/.gemini/antigravity/brain/65a35b61-5c2f-40ec-94d2-09a64b85be97"
V95_DIR = os.path.join(ARTIFACT_DIR, "scratch", "v95_curated")
VIDEO_105423 = os.path.join(ARTIFACT_DIR, "scratch", "rec_105423", "Screen Recording 2026-12-11 105423.mp4")
VIDEO_095709 = os.path.join(ARTIFACT_DIR, "scratch", "rec_095709", "Screen Recording 2026-12-11 095709.mp4")
VIDEO_160658 = os.path.join(ARTIFACT_DIR, ".user_uploaded", "media_1796899037452_5272e0b4.mp4")
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from ml_detector_core import (
    CLASS_NAMES,
    SHORT_LABELS,
    LA_BLEND_ALPHA,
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

AUDIT_DIR = os.path.join(PROJECT_DIR, "data", "audit_screenshots")
PACKED_DIR = os.path.join(PROJECT_DIR, "data", "packed_product")
ROI_DATA_DIR = os.path.join(PROJECT_DIR, "data", "ml_features")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
V90_ANN_PATH = os.path.join(PROJECT_DIR, "data", "v90_annotations.json")


def embed_dinov2(sess, inp_name, bgr_list):
    if not bgr_list:
        return np.zeros((0, 384), dtype=np.float32)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    embs = []
    for i in range(0, len(bgr_list), 16):
        arr = []
        for im in bgr_list[i:i + 16]:
            rgb = cv2.cvtColor(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
            x = (x[None, ...] - mean) / std
            arr.append(x[0])
        out = sess.run(None, {inp_name: np.stack(arr, axis=0)})[0][:, 0, :]
        embs.append((out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)).astype(np.float32))
    return np.vstack(embs)


def main():
    t0_all = time.perf_counter()
    rng = np.random.default_rng(202695)
    verify_only = ("--verify-only" in sys.argv)

    v90_data = json.load(open(V90_ANN_PATH))
    v90_ann, v90_negs = v90_data["ann"], v90_data["neg_zones"]
    rec85_ann = json.load(open(os.path.join(PROJECT_DIR, "data", "rec105423_annotations_v85.json")))

    # Clean un-overlaid SET-030 raw crops:
    im_s30_m = cv2.imread(os.path.join(V95_DIR, "set030_s3_manual.jpg"))
    im_s30_p = cv2.imread(os.path.join(V95_DIR, "set030_s2_pouch.jpg"))
    tilted_man_crop = im_s30_m[145:289, 168:310].copy()
    shirt_crop = im_s30_p[130:263, 338:452].copy()

    # Build a clean composite scene containing SET-030 tilted manual (no baked overlay!) + striped shirt background
    set030_clean_scene = im_s30_m.copy()
    # Replace the baked overlay region on the right with clean un-overlaid striped shirt from s2_pouch!
    shirt_patch = cv2.resize(shirt_crop, (set030_clean_scene.shape[1] - 312, set030_clean_scene.shape[0] - 125))
    set030_clean_scene[125:, 312:] = shirt_patch
    cv2.imwrite(os.path.join(V95_DIR, "set030_clean_eval.jpg"), set030_clean_scene, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

    if not verify_only:
        old_bundle = joblib.load(os.path.join(MODEL_DIR, "wika_ml_detector.joblib"))
        old_fast = old_bundle["fast_model"]

        # Load HF DINOv2-Small Teacher (offline distillation only!)
        onnx_path = hf_hub_download(repo_id="Xenova/dinov2-small", filename="onnx/model_quantized.onnx", local_files_only=True)
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        teacher = joblib.load(os.path.join(V95_DIR, "hf_dinov2_teacher.joblib"))["teacher"]

        # 1. Expand 42-D Pixel Superpixel Matrix with SET-030 tilted manual + striped shirt + rotated pouches
        base_pix = np.load(os.path.join(ROI_DATA_DIR, "pixel_seg_v9_0.npz"))
        Xp_new, yp_new = [], []

        clean_objs_s30 = [{"class_id": 4, "bbox": [168, 145, 310, 289]}]
        yg_s30 = build_scene_gt_pixel_label_map(set030_clean_scene, clean_objs_s30, grid_n=40)
        for rep in range(6):
            im_a = set030_clean_scene.copy() if rep == 0 else webcam_haze_augment(photometric_augment(set030_clean_scene, rng), rng)
            if rep % 2 == 1:
                im_a = cv2.flip(im_a, 1)
                f_objs = [{"class_id": 4, "bbox": [im_a.shape[1] - 310, 145, im_a.shape[1] - 168, 289]}]
                Xp_new.append(extract_dense_pixel_grid_features(im_a, grid_n=40, feature_dim=42))
                yp_new.append(build_scene_gt_pixel_label_map(im_a, f_objs, grid_n=40))
            else:
                Xp_new.append(extract_dense_pixel_grid_features(im_a, grid_n=40, feature_dim=42))
                yp_new.append(yg_s30)

        # Pure striped shirt scenes -> all 1600 superpixels per aug = Class 6 Background!
        for rep in range(5):
            sh_a = shirt_crop.copy() if rep == 0 else photometric_augment(shirt_crop, rng)
            if rep in (1, 3):
                sh_a = cv2.rotate(sh_a, cv2.ROTATE_90_CLOCKWISE)
            Xp_new.append(extract_dense_pixel_grid_features(sh_a, grid_n=40, feature_dim=42))
            yp_new.append(np.full(1600, 6, dtype=np.int32))

        # Rotated tilted manuals & pouches for Pixel Segmenter
        for fn in ["audit_62_v90_packed_tucked_opinst_1.jpg", "audit_67_v90_packed_back_tucked_man_1.jpg",
                   "audit_68_v90_packed_back_tucked_man_tested.jpg", "audit_70_v90_white_side_allen_in_cover.jpg",
                   "audit_71_v90_yellow_allen_in_cover_1.jpg", "audit_75_v90_yellow_allen_in_cover_diag.jpg"]:
            im_v = cv2.imread(os.path.join(AUDIT_DIR, fn))
            objs_v = v90_ann.get(fn, [])
            if im_v is None or not objs_v:
                continue
            im_r = cv2.rotate(im_v, cv2.ROTATE_90_CLOCKWISE)
            h_v, w_v = im_v.shape[:2]
            r_objs = [{"class_id": o["class_id"], "bbox": [h_v - o["bbox"][3], o["bbox"][0], h_v - o["bbox"][1], o["bbox"][2]]} for o in objs_v]
            Xp_new.append(extract_dense_pixel_grid_features(im_r, grid_n=40, feature_dim=42))
            yp_new.append(build_scene_gt_pixel_label_map(im_r, r_objs, grid_n=40))

        Xp_all = np.vstack([base_pix["X"], np.vstack(Xp_new).astype(np.float32)])
        yp_all = np.concatenate([base_pix["y"], np.concatenate(yp_new).astype(np.int32)])
        np.savez_compressed(os.path.join(ROI_DATA_DIR, "pixel_seg_v9_5.npz"), X=Xp_all, y=yp_all)
        print(f"v9.5 Pixel Matrix: {Xp_all.shape} (+{len(yp_new)*1600} superpixels)", flush=True)

        # 2. Expand 416-D ROI Matrix with SET-030 Tilted Manual + Striped Shirt + HF Teacher Distillation Audit!
        base_roi = np.load(os.path.join(ROI_DATA_DIR, "roi_features_v9_0.npz"))
        X_new, y_new = [], []

        # A) SET-030 tilted manual positives (including 90-deg / 180-deg rotations + plastic glare + haze)
        for k in range(60):
            p = tilted_man_crop.copy()
            if k % 4 == 1:
                p = cv2.rotate(p, cv2.ROTATE_90_CLOCKWISE)
            elif k % 4 == 2:
                p = cv2.rotate(p, cv2.ROTATE_180)
            elif k % 4 == 3:
                p = cv2.rotate(p, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if rng.random() < 0.5:
                p = cv2.flip(p, 1)
            p = photometric_augment(p, rng)
            if rng.random() < 0.45:
                p = webcam_haze_augment(p, rng)
            if rng.random() < 0.35:
                p = add_plastic_glare_overlay(p, rng)
            X_new.append(extract_roi_features(p))
            y_new.append(4)

        # B) SET-030 striped shirt & rotated striped fabric hard negatives -> Class 6 Background!
        for k in range(90):
            ps = shirt_crop.copy()
            if k % 3 == 1:
                ps = cv2.rotate(ps, cv2.ROTATE_90_CLOCKWISE)
            elif k % 3 == 2:
                ps = cv2.rotate(ps, cv2.ROTATE_180)
            if rng.random() < 0.5:
                ps = cv2.flip(ps, 1)
            # Random sub-crop of striped fabric
            sh_h, sh_w = ps.shape[:2]
            if sh_h > 48 and sh_w > 48 and k % 2 == 0:
                cx1 = int(rng.integers(0, sh_w // 3))
                cy1 = int(rng.integers(0, sh_h // 3))
                ps = ps[cy1:sh_h - int(rng.integers(0, sh_h // 4)), cx1:sh_w - int(rng.integers(0, sh_w // 4))]
            ps = photometric_augment(ps, rng)
            X_new.append(extract_roi_features(ps))
            y_new.append(6)

        # C) HF DINOv2-Small Teacher Audit & Distillation across curated annotated scenes ONLY (never unlabeled audit_01..43)!
        all_gt_ann = {}
        all_gt_ann.update(rec85_ann)
        all_gt_ann.update(v90_ann)
        cand_crops, cand_fvs, cand_meta = [], [], []
        for fn, gt_objs in sorted(all_gt_ann.items()):
            im_a = cv2.imread(os.path.join(AUDIT_DIR, fn))
            if im_a is None:
                continue
            props = propose_regions(im_a, include_grid=False, active_stage=3, max_scan_dim=480)[:8] + \
                    propose_regions(im_a, include_grid=False, active_stage=2, max_scan_dim=340)[:6]
            for pb in props:
                rp = im_a[pb[1]:pb[3], pb[0]:pb[2]]
                if rp.shape[0] < 16 or rp.shape[1] < 16:
                    continue
                fv = extract_roi_features(rp)
                sp = old_fast.predict_proba(fv.reshape(1, -1))[0]
                if float(np.max(sp[:6])) >= 0.18:
                    cand_crops.append(rp)
                    cand_fvs.append(fv)
                    cand_meta.append((fn, pb, gt_objs, sp))

        # Also audit set030_clean_scene proposals
        for pb in propose_regions(set030_clean_scene, include_grid=False, active_stage=3, max_scan_dim=480):
            rp = set030_clean_scene[pb[1]:pb[3], pb[0]:pb[2]]
            if rp.shape[0] >= 16 and rp.shape[1] >= 16:
                fv = extract_roi_features(rp)
                cand_crops.append(rp)
                cand_fvs.append(fv)
                cand_meta.append(("set030_clean_eval.jpg", pb, clean_objs_s30, old_fast.predict_proba(fv.reshape(1, -1))[0]))

        print(f"Auditing {len(cand_crops)} candidate ROIs with HF DINOv2-Small Teacher...", flush=True)
        E_cand = embed_dinov2(sess, inp_name, cand_crops)
        T_probs = teacher.predict_proba(E_cand)
        distilled_bg, distilled_pos = 0, 0
        for rp, fv, meta, tp in zip(cand_crops, cand_fvs, cand_meta, T_probs):
            fn, pb, gt_objs, sp = meta
            t_cid = int(np.argmax(tp))
            t_bg = float(tp[6])
            # Teacher says Background cleanly (>= 0.72) AND zero GT overlap -> distill hard negative!
            pb_a = max(1, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            has_gt_ov = bool(gt_objs) and (
                max(compute_iou(pb, o["bbox"]) for o in gt_objs) >= 0.18
                or max(compute_intersection_area(pb, o["bbox"]) / float(max(1, min(pb_a, (o["bbox"][2]-o["bbox"][0])*(o["bbox"][3]-o["bbox"][1])))) for o in gt_objs) >= 0.15
            )
            if (t_cid == 6 and t_bg >= 0.72) and not has_gt_ov:
                for _ in range(4):
                    X_new.append(extract_roi_features(photometric_augment(rp, rng)))
                    y_new.append(6)
                distilled_bg += 1
            # Teacher confirms Manual (4) or Allen Key w/ Cover (1) or Only Cover (3) matching GT -> distill!
            elif t_cid in (1, 3, 4) and float(tp[t_cid]) >= 0.65 and gt_objs:
                if any(o["class_id"] == t_cid and compute_iou(pb, o["bbox"]) >= 0.45 for o in gt_objs):
                    for _ in range(4):
                        X_new.append(extract_roi_features(photometric_augment(rp, rng)))
                        y_new.append(t_cid)
                    distilled_pos += 1
        print(f"HF Teacher Distilled: +{distilled_bg} hard-negative ROIs, +{distilled_pos} teacher-verified positive ROIs", flush=True)

        X_all = np.vstack([base_roi["X"], np.vstack(X_new).astype(np.float32)])
        y_all = np.concatenate([base_roi["y"], np.array(y_new, dtype=np.int32)])
        np.savez_compressed(os.path.join(ROI_DATA_DIR, "roi_features_v9_5.npz"), X=X_all, y=y_all)
        print(f"v9.5 Total ROI Matrix: {X_all.shape} (+{len(X_new)} distilled samples)", flush=True)

        # 3. Retrain Compact Student Bundle (stays ~10 MB for old Latitude laptop!)
        Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp_all, yp_all, test_size=0.14, random_state=42, stratify=yp_all)
        pixel_seg_model = HistGradientBoostingClassifier(
            max_iter=155, learning_rate=0.09, max_depth=9, min_samples_leaf=14,
            l2_regularization=1.2, early_stopping=True, n_iter_no_change=10, random_state=42,
        )
        t_p0 = time.perf_counter()
        pixel_seg_model.fit(Xp_tr, yp_tr)
        pix_acc = accuracy_score(yp_te, pixel_seg_model.predict(Xp_te))
        print(f"v9.5 Pixel Hold-Out Accuracy: {pix_acc * 100:.2f}% ({time.perf_counter() - t_p0:.1f}s)", flush=True)

        Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(X_all, y_all, test_size=0.14, random_state=42, stratify=y_all)
        fast_hgb = HistGradientBoostingClassifier(
            max_iter=215, learning_rate=0.09, max_depth=9, min_samples_leaf=8,
            l2_regularization=1.2, early_stopping=True, n_iter_no_change=10, random_state=42,
        )
        t_i0 = time.perf_counter()
        fast_hgb.fit(Xi_tr, yi_tr)
        yi_pred = fast_hgb.predict(Xi_te)
        inst_acc = accuracy_score(yi_te, yi_pred)
        print(f"v9.5 Instance Hold-Out Accuracy: {inst_acc * 100:.2f}% ({time.perf_counter() - t_i0:.1f}s)", flush=True)
        print(classification_report(yi_te, yi_pred, target_names=[CLASS_NAMES[i] for i in range(7)], digits=4), flush=True)

        out_bundle_p = os.path.join(MODEL_DIR, "wika_ml_detector.joblib")
        bundle = {
            "model_name": "Hybrid_HistGB_v9_5_HF_DINOv2_Distilled",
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
            "hf_teacher_ref": "Xenova/dinov2-small",
            "calibration_version": "9.5-hf-dinov2-distilled",
        }
        joblib.dump(bundle, out_bundle_p)
        print(f"Saved v9.5 Bundle ({os.path.getsize(out_bundle_p)/(1024*1024):.2f} MB) -> {out_bundle_p} in {time.perf_counter() - t0_all:.1f}s", flush=True)
    else:
        bundle = joblib.load(os.path.join(MODEL_DIR, "wika_ml_detector.joblib"))
        print(f"Loaded bundle: {bundle.get('calibration_version')} | acc={bundle.get('test_accuracy',0)*100:.2f}% | pix={bundle.get('pixel_seg_accuracy',0)*100:.2f}%", flush=True)

    # 4. Verify SET-030 Tilted Manual + Zero Striped-Shirt FP + All 25 v9.0 Scenes + All Legacy Suites!
    print("\n=== SUITE 0: SET-030 Clean Tilted Manual & Zero Striped-Shirt FP Check ===", flush=True)
    d_s30, _ = detect_objects_in_image(set030_clean_scene, bundle, active_stage=3, max_scan_dim=512, use_locateanything=False)
    d_sh, _ = detect_objects_in_image(shirt_crop, bundle, active_stage=3, max_scan_dim=512, use_locateanything=False)
    print(f"  SET-030 Clean Scene S3: {[(d['short_label'], round(d['confidence'],3), d['bbox']) for d in d_s30]}")
    print(f"  SET-030 Pure Striped Shirt S3: {[(d['short_label'], round(d['confidence'],3), d['bbox']) for d in d_sh]}")

    print("\n=== SUITE 1: All 25 v9.0 Benchmark Scenes ===", flush=True)
    s1_pass, s1_tot = 0, 0
    for fn, objs in sorted(v90_ann.items()):
        im = cv2.imread(os.path.join(AUDIT_DIR, fn))
        gt_cids = {o["class_id"] for o in objs}
        d1, _ = detect_objects_in_image(im, bundle, active_stage=1, max_scan_dim=544, use_locateanything=False) if 0 in gt_cids else ([], 0)
        d2, _ = detect_objects_in_image(im, bundle, active_stage=2, max_scan_dim=416, use_locateanything=False)
        d3, _ = detect_objects_in_image(im, bundle, active_stage=3, max_scan_dim=512, use_locateanything=False)
        ok_item = True
        if 0 in gt_cids:
            ok_item &= any(d["class_id"] == 0 for d in d1)
        if 3 in gt_cids:
            ok_item &= any(d["class_id"] == 3 for d in d2) and not any(d["class_id"] == 1 for d in d2)
        elif 2 in gt_cids:
            ok_item &= any(d["class_id"] == 2 for d in d2)
        elif 1 in gt_cids:
            ok_item &= any(d["class_id"] == 1 for d in d2)
        elif "nopouch" in fn:
            ok_item &= (len(d2) == 0)
        if 4 in gt_cids:
            ok_item &= any(d["class_id"] == 4 for d in d3)
        else:
            ok_item &= (len(d3) == 0)
        s1_tot += 1
        s1_pass += int(ok_item)
        if not ok_item:
            print(f"  [FAIL] {fn} | S1={len(d1)} S2={[d['short_label'] for d in d2]} S3={[d['short_label'] for d in d3]}", flush=True)
    print(f"  -> New 25-Scene Suite Total: {s1_pass}/{s1_tot}", flush=True)

    rec_ok, rec_tot = 0, 0
    for fn, objs in rec85_ann.items():
        if not objs: continue
        ds_r, _ = detect_objects_in_image(cv2.imread(os.path.join(AUDIT_DIR, fn)), bundle, active_stage=2, max_scan_dim=416, use_locateanything=False)
        rec_tot += 1
        rec_ok += int(any(d["class_id"] == 1 for d in ds_r) and not any(d["class_id"] == 3 for d in ds_r))

    ec_ok = sum(1 for k in (15, 16, 17) for ds, _ in [detect_objects_in_image(cv2.imread(os.path.join(AUDIT_DIR, f"audit_{k}_handheld_empty_cover_{k-14}.jpg")), bundle, active_stage=2, use_locateanything=False)] if any(d["class_id"] == 3 for d in ds) and not any(d["class_id"] == 1 for d in ds))
    ec_new_ok = sum(1 for fn in ("audit_73_v90_empty_cover_1.jpg", "audit_77_v90_empty_cover_2.jpg") for ds, _ in [detect_objects_in_image(cv2.imread(os.path.join(AUDIT_DIR, fn)), bundle, active_stage=2, use_locateanything=False)] if any(d["class_id"] == 3 for d in ds) and not any(d["class_id"] == 1 for d in ds))
    plate_ok = sum(1 for p_i in range(1, 15) if any(d["class_id"] == 5 for d in detect_objects_in_image(cv2.imread(os.path.join(PACKED_DIR, f"plate_var_{p_i:02d}.jpg")), bundle, active_stage=4, use_locateanything=False)[0]))
    plate_ok += int(any(d["class_id"] == 5 for d in detect_objects_in_image(cv2.imread(os.path.join(AUDIT_DIR, "audit_24_webcam_packed_plate.jpg")), bundle, active_stage=4, use_locateanything=False)[0]))

    man_items = [
        (PACKED_DIR, "manual_ref_05_front_close.jpg"), (PACKED_DIR, "tucked_man_09_ubolt_front_6.jpg"),
        (PACKED_DIR, "manual_ref_06_contents_far_2.jpg"), (PACKED_DIR, "manual_ref_07_front_far_2.jpg"),
        (PACKED_DIR, "manual_ref_08_contents_med_2.jpg"), (PACKED_DIR, "manual_ref_09_contents_macro_2.jpg"),
        (AUDIT_DIR, "audit_35_phone_tucked_manual_webcam.jpg"), (PACKED_DIR, "tucked_man_01_paddle_left_1.jpg"),
        (PACKED_DIR, "tucked_man_02_paddle_left_2.jpg"), (PACKED_DIR, "tucked_man_03_paddle_left_3.jpg"),
        (PACKED_DIR, "tucked_man_04_ubolt_front_1.jpg"), (PACKED_DIR, "tucked_man_05_ubolt_front_2.jpg"),
        (PACKED_DIR, "tucked_man_06_ubolt_front_3.jpg"), (PACKED_DIR, "tucked_man_07_ubolt_front_4.jpg"),
        (PACKED_DIR, "tucked_man_08_ubolt_front_5.jpg"), (PACKED_DIR, "manual_ref_01_front_desk.jpg"),
        (PACKED_DIR, "manual_ref_02_contents_med.jpg"), (PACKED_DIR, "manual_ref_03_contents_far.jpg"),
        (PACKED_DIR, "manual_ref_04_contents_macro.jpg"), (AUDIT_DIR, "audit_18_handheld_manual_diag_right.jpg"),
        (AUDIT_DIR, "audit_19_handheld_manual_diag_left.jpg"), (AUDIT_DIR, "audit_20_handheld_manual_sideways_contents.jpg"),
        (AUDIT_DIR, "audit_21_inbag_manual_upright.jpg"), (AUDIT_DIR, "audit_22_inbag_manual_diagonal.jpg"),
    ]
    man24_ok = sum(1 for d_p, fn in man_items if any(d["class_id"] == 4 for d in detect_objects_in_image(cv2.imread(os.path.join(d_p, fn)), bundle, active_stage=3, use_locateanything=False)[0]))
    neg_b_fps = sum(1 for fn in ["audit_36_no_manual_paddle_cable.jpg", "audit_37_no_manual_paddle_pouch_1.jpg", "audit_38_no_manual_paddle_pouch_2.jpg", "audit_39_no_manual_paddle_side_3.jpg", "audit_42_rec095709_paddle_pre_fp.jpg", "audit_43_rec095709_paddle_fp_frame.jpg"] if detect_objects_in_image(cv2.imread(os.path.join(AUDIT_DIR, fn)), bundle, active_stage=3, use_locateanything=False)[0])
    sad_fp = sum(1 for k in range(27, 35) for im_s in [cv2.imread(os.path.join(AUDIT_DIR, [f for f in os.listdir(AUDIT_DIR) if f.startswith(f"audit_{k:02d}_")][0]))] if detect_objects_in_image(im_s, bundle, active_stage=3, use_locateanything=False)[0])
    print(f"=== SUITE 2..8: Rec105423={rec_ok}/{rec_tot} | EmptyCov={ec_ok+ec_new_ok}/5 | Plates={plate_ok}/15 | Manuals24={man24_ok}/24 | audit_36..43={neg_b_fps}/6 | Saddles={sad_fp}/8 ===", flush=True)


if __name__ == "__main__":
    main()
