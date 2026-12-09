"""
Step 2: Builds both:
  1. Rich Multi-Modal ML ROI Feature Dataset (positives + augmented composites + mined hard negatives)
  2. Standard Ultralytics YOLOv8 Object Detection Dataset (data.yaml + augmented train/val images & normalized txt labels)
  3. Synthetic Multi-Object Test Scenes (containing BOTH Flow Detector & Allen Key in the same scene)
"""

import os
import sys
import json
import random
import cv2
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_DIR = r"C:/Users/Administrator/.gemini/antigravity/scratch/wika-flow-detector-ml"
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))
from ml_detector_core import propose_regions, compute_iou, extract_roi_features, clip_box

RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw_images")
ROI_DATA_DIR = os.path.join(PROJECT_DIR, "data", "ml_features")
YOLO_DIR = os.path.join(PROJECT_DIR, "data", "yolo_dataset")
SYNTH_TEST_DIR = os.path.join(PROJECT_DIR, "data", "synthetic_multi_object")

for d in [
    ROI_DATA_DIR,
    SYNTH_TEST_DIR,
    os.path.join(YOLO_DIR, "images", "train"),
    os.path.join(YOLO_DIR, "images", "val"),
    os.path.join(YOLO_DIR, "labels", "train"),
    os.path.join(YOLO_DIR, "labels", "val"),
]:
    os.makedirs(d, exist_ok=True)

with open(os.path.join(PROJECT_DIR, "data", "annotations.json"), "r", encoding="utf-8") as f:
    ann_json = json.load(f)
ANNOTATIONS = ann_json["annotations"]


def photometric_augment(patch, rng):
    out = patch.astype(np.float32)
    # Brightness & contrast
    alpha = rng.uniform(0.75, 1.28)
    beta = rng.uniform(-24.0, 24.0)
    out = np.clip(out * alpha + beta, 0, 255).astype(np.uint8)
    # Mild HSV shift
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[:, :, 0] = (hsv[:, :, 0] + rng.integers(-5, 6)) % 180
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] + rng.integers(-22, 23), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + rng.integers(-20, 21), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    # Optional blur or Gaussian noise
    r = rng.random()
    if r < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), 0.8)
    elif r < 0.55:
        noise = rng.normal(0, rng.uniform(3.0, 9.0), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def extract_clean_allen_rgba():
    """Extracts clean foreground patch + alpha mask of the L-shaped Allen key from ref_08."""
    im = cv2.imread(os.path.join(RAW_DIR, "ref_08_allen_key_catalog.jpg"))
    box = ANNOTATIONS["ref_08_allen_key_catalog.jpg"][0]["bbox"]
    x1, y1, x2, y2 = box
    crop = im[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    alpha = np.clip((242.0 - gray.astype(np.float32)) / 35.0, 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.5)
    return crop, alpha


def extract_clean_fd_rgba():
    """Extracts clean foreground red Flow Detector housing + alpha mask from ref_09."""
    im = cv2.imread(os.path.join(RAW_DIR, "ref_09_flow_detector_catalog.jpg"))
    box = ANNOTATIONS["ref_09_flow_detector_catalog.jpg"][0]["bbox"]
    x1, y1, x2, y2 = box
    crop = im[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    alpha = np.clip((246.0 - gray.astype(np.float32)) / 20.0, 0.0, 1.0)
    return crop, alpha


def sample_clean_backgrounds(raw_images_dict, annotations, n_patches=60, size=(320, 320), rng=None):
    bgs = []
    fnames = list(raw_images_dict.keys())
    attempts = 0
    while len(bgs) < n_patches and attempts < 800:
        attempts += 1
        fn = fnames[int(rng.integers(0, len(fnames)))]
        if "ref_" in fn:
            continue
        im = raw_images_dict[fn]
        h, w = im.shape[:2]
        pw = min(w - 10, rng.integers(180, 420))
        ph = min(h - 10, rng.integers(180, 420))
        x1 = int(rng.integers(0, w - pw))
        y1 = int(rng.integers(0, h - ph))
        cand = [x1, y1, x1 + pw, y1 + ph]
        if all(compute_iou(cand, o["bbox"]) == 0.0 for o in annotations[fn]):
            bgs.append(cv2.resize(im[y1:y1+ph, x1:x1+pw], size))
    # Also add plain neutral white/gray/blue studio backgrounds
    for color in [(248, 248, 248), (210, 212, 215), (190, 115, 20), (165, 175, 180)]:
        canvas = np.full((size[1], size[0], 3), color, dtype=np.uint8)
        bgs.append(canvas)
    return bgs


def add_plastic_glare_overlay(patch, rng):
    """Simulates plastic bag specular reflection streaks so the ML model is glare-robust."""
    out = patch.astype(np.float32)
    h, w = patch.shape[:2]
    overlay = np.zeros((h, w), dtype=np.float32)
    for _ in range(int(rng.integers(1, 4))):
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(overlay, p1, p2, float(rng.uniform(40, 95)), thickness=int(rng.integers(2, 7)))
    overlay = cv2.GaussianBlur(overlay, (11, 11), 3.0)
    out = np.clip(out + overlay[:, :, None], 0, 255).astype(np.uint8)
    return out


def main():
    rng = np.random.default_rng(SEED)
    raw_imgs = {fn: cv2.imread(os.path.join(RAW_DIR, fn)) for fn in ANNOTATIONS}

    X_list, y_list, src_list = [], [], []

    # ------------------------------------------------------------------
    # 1. Extract Positive Samples & Hard Negatives from all 9 base images
    # ------------------------------------------------------------------
    for fn, objs in ANNOTATIONS.items():
        img = raw_imgs[fn]
        h, w = img.shape[:2]

        # A. Ground-truth positive crops + jittered & photometric/geometric augmentations
        for obj in objs:
            cid = obj["class_id"]
            gx1, gy1, gx2, gy2 = obj["bbox"]
            gw, gh = gx2 - gx1, gy2 - gy1
            gt_crop = img[gy1:gy2, gx1:gx2]

            # Exact GT
            X_list.append(extract_roi_features(gt_crop))
            y_list.append(cid)
            src_list.append(fn)

            # Augmentations per GT instance (more for Allen key to balance class counts)
            n_aug = 32 if cid == 0 else 110
            for k in range(n_aug):
                jx1 = gx1 + int(rng.uniform(-0.07, 0.06) * gw)
                jy1 = gy1 + int(rng.uniform(-0.07, 0.06) * gh)
                jx2 = gx2 + int(rng.uniform(-0.06, 0.07) * gw)
                jy2 = gy2 + int(rng.uniform(-0.06, 0.07) * gh)
                jbox = clip_box([jx1, jy1, jx2, jy2], w, h)
                if compute_iou(jbox, obj["bbox"]) < 0.72:
                    jbox = obj["bbox"]
                patch = img[jbox[1]:jbox[3], jbox[0]:jbox[2]].copy()

                # Orientation augmentations
                if rng.random() < 0.5:
                    patch = cv2.flip(patch, 1)
                if cid == 1:
                    # Allen key can appear in any of the 4 90-deg orientations or vertical flip!
                    rot_choice = int(rng.integers(0, 4))
                    if rot_choice == 1:
                        patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
                    elif rot_choice == 2:
                        patch = cv2.rotate(patch, cv2.ROTATE_180)
                    elif rot_choice == 3:
                        patch = cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    if rng.random() < 0.35:
                        patch = add_plastic_glare_overlay(patch, rng)

                patch = photometric_augment(patch, rng)
                X_list.append(extract_roi_features(patch))
                y_list.append(cid)
                src_list.append(fn)

        # B. Mine Real Region Proposals (Positives with IoU >= 0.74, Hard Negatives with max IoU < 0.28)
        props = propose_regions(img, include_grid=True)
        for pbox in props:
            ious = [(compute_iou(pbox, o["bbox"]), o["class_id"]) for o in objs]
            best_iou, best_cid = max(ious, key=lambda t: t[0])
            roi = img[pbox[1]:pbox[3], pbox[0]:pbox[2]]
            if best_iou >= 0.74:
                X_list.append(extract_roi_features(roi))
                y_list.append(best_cid)
                src_list.append(fn)
            elif best_iou < 0.26:
                X_list.append(extract_roi_features(roi))
                y_list.append(2)  # Background / Hard Negative
                src_list.append(fn)

        # C. Explicit targeted hard-negative sub-crops (e.g., partial silver nameplate alone, yellow sticker, zip-tie)
        if fn == "scene_05_fsfd4_closeup.jpg":
            # Silver nameplate alone without red housing -> must be Background (not full detector!)
            nameplate = img[375:615, 220:605]
            for _ in range(18):
                X_list.append(extract_roi_features(photometric_augment(nameplate, rng)))
                y_list.append(2)
                src_list.append(fn)
        if fn == "scene_07_allen_key_bag.jpg":
            # Yellow CAUTION label alone, top red bag zipper alone, black zip-tie alone
            hard_boxes = [
                [140, 365, 515, 592],  # yellow CAUTION sticker
                [45, 195, 615, 295],   # ziplock red stripe & bag top
                [170, 5, 345, 390],    # black zip-tie
                [45, 195, 615, 740],   # entire bag (too loose, IoU ~ 0.19)
            ]
            for hb in hard_boxes:
                hcrop = img[hb[1]:hb[3], hb[0]:hb[2]]
                for _ in range(15):
                    aug_h = photometric_augment(hcrop, rng)
                    if rng.random() < 0.5:
                        aug_h = cv2.rotate(aug_h, cv2.ROTATE_90_CLOCKWISE)
                    X_list.append(extract_roi_features(aug_h))
                    y_list.append(2)
                    src_list.append(fn)

    # ------------------------------------------------------------------
    # 2. Composite Allen Key & Flow Detector onto Diverse Real Backgrounds
    # ------------------------------------------------------------------
    ak_fg, ak_alpha = extract_clean_allen_rgba()
    fd_fg, fd_alpha = extract_clean_fd_rgba()
    bgs = sample_clean_backgrounds(raw_imgs, ANNOTATIONS, n_patches=50, size=(360, 360), rng=rng)

    # Generate 220 composite Allen Key samples across all 4 orientations & real backgrounds
    for i in range(220):
        bg = bgs[int(rng.integers(0, len(bgs)))].copy()
        fg = ak_fg.copy()
        al = ak_alpha.copy()
        rot = int(rng.integers(0, 4))
        if rot == 1:
            fg = cv2.rotate(fg, cv2.ROTATE_90_CLOCKWISE)
            al = cv2.rotate(al, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 2:
            fg = cv2.rotate(fg, cv2.ROTATE_180)
            al = cv2.rotate(al, cv2.ROTATE_180)
        elif rot == 3:
            fg = cv2.rotate(fg, cv2.ROTATE_90_COUNTERCLOCKWISE)
            al = cv2.rotate(al, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if rng.random() < 0.5:
            fg = cv2.flip(fg, 1)
            al = cv2.flip(al, 1)

        # Resize background to match fg + slight margin
        fh, fw = fg.shape[:2]
        pad_x = int(rng.uniform(0.02, 0.09) * fw)
        pad_y = int(rng.uniform(0.02, 0.09) * fh)
        canvas = cv2.resize(bg, (fw + 2 * pad_x, fh + 2 * pad_y))
        roi_bg = canvas[pad_y:pad_y+fh, pad_x:pad_x+fw].astype(np.float32)
        comp = (fg.astype(np.float32) * al[:, :, None] + roi_bg * (1.0 - al[:, :, None])).astype(np.uint8)
        canvas[pad_y:pad_y+fh, pad_x:pad_x+fw] = comp
        if rng.random() < 0.45:
            canvas = add_plastic_glare_overlay(canvas, rng)
        canvas = photometric_augment(canvas, rng)
        X_list.append(extract_roi_features(canvas))
        y_list.append(1)
        src_list.append("synthetic_allen_composite")

    # Generate 120 composite Flow Detector samples across diverse real backgrounds
    for i in range(120):
        bg = bgs[int(rng.integers(0, len(bgs)))].copy()
        fg = fd_fg.copy()
        al = fd_alpha.copy()
        if rng.random() < 0.5:
            fg = cv2.flip(fg, 1)
            al = cv2.flip(al, 1)
        fh, fw = fg.shape[:2]
        pad_x = int(rng.uniform(0.02, 0.08) * fw)
        pad_y = int(rng.uniform(0.02, 0.08) * fh)
        canvas = cv2.resize(bg, (fw + 2 * pad_x, fh + 2 * pad_y))
        roi_bg = canvas[pad_y:pad_y+fh, pad_x:pad_x+fw].astype(np.float32)
        comp = (fg.astype(np.float32) * al[:, :, None] + roi_bg * (1.0 - al[:, :, None])).astype(np.uint8)
        canvas[pad_y:pad_y+fh, pad_x:pad_x+fw] = comp
        canvas = photometric_augment(canvas, rng)
        X_list.append(extract_roi_features(canvas))
        y_list.append(0)
        src_list.append("synthetic_fd_composite")

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int32)
    sources = np.array(src_list)

    np.savez_compressed(
        os.path.join(ROI_DATA_DIR, "roi_features_dataset.npz"),
        X=X,
        y=y,
        sources=sources,
    )

    unique, counts = np.unique(y, return_counts=True)
    print("=== ML ROI Feature Dataset Built ===")
    print(f"Total samples: {len(y)}, Feature dims: {X.shape[1]}")
    for u, c in zip(unique, counts):
        lbl = {0: "Flow Detector (0)", 1: "Allen Key (1)", 2: "Background/Hard-Neg (2)"}[int(u)]
        print(f"  {lbl:26s}: {c:4d} samples")

    # ------------------------------------------------------------------
    # 3. Create Realistic Synthetic Multi-Object Scenes (Both Objects Together!)
    #    & Export Full YOLO Format Object Detection Dataset (120 images)
    # ------------------------------------------------------------------
    synth_annotations = {}
    # Scene A: Blue workbench containing BOTH WIKA FSFD 4 Flow Detector AND Special Allen Key
    bench_img = raw_imgs["scene_07_allen_key_bag.jpg"].copy()  # 768x1024, Allen key at y=600..730
    fsfd_close = raw_imgs["scene_05_fsfd4_closeup.jpg"][52:708, 168:635]
    # Place scaled WIKA FSFD 4 housing on top-right blue workbench surface (y=35..335, x=480..715)
    fd_h, fd_w = 290, 210
    fd_scaled = cv2.resize(fsfd_close, (fd_w, fd_h))
    bench_img[35:35+fd_h, 520:520+fd_w] = fd_scaled
    s1_name = "multi_01_workbench_both.jpg"
    cv2.imwrite(os.path.join(SYNTH_TEST_DIR, s1_name), bench_img)
    synth_annotations[s1_name] = [
        {"class_id": 0, "label": "flow_detector", "bbox": [520, 35, 520 + fd_w, 35 + fd_h]},
        {"class_id": 1, "label": "allen_key", "bbox": [74, 600, 608, 730]},
    ]

    # Scene B: Wall display board scene with mounted Allen key beside the board
    board_img = raw_imgs["scene_03_fsfd_board_1.jpg"].copy()  # 768x1024
    ak_rot = cv2.resize(ak_fg, (135, 360))
    ak_al_rot = cv2.resize(ak_alpha, (135, 360))
    bx, by = 605, 430
    bg_sub = board_img[by:by+360, bx:bx+135].astype(np.float32)
    board_img[by:by+360, bx:bx+135] = (ak_rot.astype(np.float32) * ak_al_rot[:, :, None] + bg_sub * (1.0 - ak_al_rot[:, :, None])).astype(np.uint8)
    s2_name = "multi_02_board_and_allen_key.jpg"
    cv2.imwrite(os.path.join(SYNTH_TEST_DIR, s2_name), board_img)
    synth_annotations[s2_name] = [
        {"class_id": 0, "label": "flow_detector", "bbox": [300, 162, 386, 333]},
        {"class_id": 1, "label": "allen_key", "bbox": [bx, by, bx + 135, by + 360]},
    ]

    with open(os.path.join(SYNTH_TEST_DIR, "multi_annotations.json"), "w", encoding="utf-8") as f:
        json.dump(synth_annotations, f, indent=2)

    # Export YOLO format dataset (train + val) with 110 augmented full scenes
    all_scenes = []
    for fn, objs in ANNOTATIONS.items():
        all_scenes.append((raw_imgs[fn], objs, fn))
    for fn, objs in synth_annotations.items():
        all_scenes.append((cv2.imread(os.path.join(SYNTH_TEST_DIR, fn)), objs, fn))

    yolo_idx = 0
    for aug_round in range(10):
        for base_im, objs, fn in all_scenes:
            im_aug = base_im.copy()
            h, w = im_aug.shape[:2]
            boxes_aug = [o["bbox"][:] for o in objs]
            cids_aug = [o["class_id"] for o in objs]

            if aug_round > 0:
                im_aug = photometric_augment(im_aug, rng)
                if rng.random() < 0.5:
                    im_aug = cv2.flip(im_aug, 1)
                    boxes_aug = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes_aug]

            split = "val" if (yolo_idx % 5 == 0) else "train"
            stem = f"wika_{yolo_idx:04d}"
            cv2.imwrite(os.path.join(YOLO_DIR, "images", split, f"{stem}.jpg"), im_aug)
            lines = []
            for cid, (x1, y1, x2, y2) in zip(cids_aug, boxes_aug):
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw_n = (x2 - x1) / float(w)
                bh_n = (y2 - y1) / float(h)
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw_n:.6f} {bh_n:.6f}")
            with open(os.path.join(YOLO_DIR, "labels", split, f"{stem}.txt"), "w", encoding="utf-8") as lf:
                lf.write("\n".join(lines) + "\n")
            yolo_idx += 1

    yaml_content = (
        f"path: {YOLO_DIR.replace(os.sep, '/')}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 2\n"
        "names:\n"
        "  0: fire_sprinkler_flow_detector\n"
        "  1: allen_key\n"
    )
    with open(os.path.join(YOLO_DIR, "data.yaml"), "w", encoding="utf-8") as yf:
        yf.write(yaml_content)
    print(f"Exported YOLO dataset ({yolo_idx} scene images + normalized labels) to {YOLO_DIR}")


if __name__ == "__main__":
    main()
