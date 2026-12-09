"""
Step 3 & 4: Train, Fine-Tune, Analyze, and Evaluate the Multi-Class ML Object Detection Models
for Fire Sprinkler Flow Detectors (Class 0) and Allen Key (Class 1).
"""

import os
PROJECT_DIR = r"C:/Users/Administrator/.gemini/antigravity/scratch/wika-flow-detector-ml"
os.environ["MPLCONFIGDIR"] = os.path.join(PROJECT_DIR, "outputs", ".mplconfig")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import sys
import json
import time
import joblib
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))
from ml_detector_core import (
    CLASS_NAMES,
    compute_iou,
    detect_objects_in_image,
)

DATA_NPZ = os.path.join(PROJECT_DIR, "data", "ml_features", "roi_features_dataset.npz")
RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw_images")
SYNTH_DIR = os.path.join(PROJECT_DIR, "data", "synthetic_multi_object")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
CHART_DIR = os.path.join(PROJECT_DIR, "outputs", "charts")
DET_DIR = os.path.join(PROJECT_DIR, "outputs", "detections")

for d in [MODEL_DIR, CHART_DIR, DET_DIR]:
    os.makedirs(d, exist_ok=True)


FEATURE_NAMES_GEOM = [
    "Geom: Log Aspect Ratio",
    "Geom: Max Elongation",
    "Geom: Aspect W/(W+H)",
    "Color: Red Total Ratio",
    "Color: Red Strict Ratio",
    "Color: Red Upper-Half",
    "Color: Red Lower-Half",
    "Color: Red Center Core",
    "Color: Red Outer Ring",
    "Color: Yellow Caution Total",
    "Color: Yellow Caution Core",
    "Color: White Interior",
    "Metal: Mean Metallic Edge",
    "Metal: Center Metallic Edge",
    "L-Shape: Active Horiz Arm",
    "L-Shape: Opp Horiz Border",
    "L-Shape: Active Vert Arm",
    "L-Shape: Opp Vert Border",
    "L-Shape: Orthogonal Asymmetry",
    "L-Shape: Box 4-Side Symmetry",
    "L-Shape: Corner Peak Ratio",
    "Metal: Achromatic Silver Ratio",
    "Edge: High-Gradient Density",
    "Texture: Luminance StdDev",
]


def build_feature_names():
    names = [f"HOG_Block_{i:03d}" for i in range(288)]
    for half in ["Top", "Bot"]:
        for b in range(6):
            names.append(f"HSV_{half}_HueBin_{b}")
        for b in range(3):
            names.append(f"HSV_{half}_SatBin_{b}")
        for b in range(3):
            names.append(f"HSV_{half}_ValBin_{b}")
    names.extend(FEATURE_NAMES_GEOM)
    return names


def draw_detections(img_bgr, detections):
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    line_thick = max(3, int(round(min(h, w) / 200.0)))
    font_scale = max(0.60, min(h, w) / 1100.0)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cid = det["class_id"]
        conf = det["confidence"]
        # Green for Flow Detector, Vivid Orange-Gold / Cyan-Blue border for Allen Key
        if cid == 0:
            box_color = (40, 215, 50)     # BGR bright green
            bg_color = (25, 145, 30)
        else:
            box_color = (0, 165, 255)     # BGR vivid amber-orange
            bg_color = (0, 115, 210)

        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, line_thick)
        label_txt = f"{det['short_label']}: {conf*100:.1f}%"
        (tw, th), baseline = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty1 = max(0, y1 - th - 12)
        ty2 = ty1 + th + 10
        tx2 = min(w, x1 + tw + 12)
        cv2.rectangle(vis, (x1, ty1), (tx2, ty2), bg_color, -1)
        cv2.putText(
            vis,
            label_txt,
            (x1 + 6, ty2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return vis


def evaluate_object_detection_map(all_eval_scenes, model_bundle):
    """
    Evaluates scene-level object detection metrics (TP, FP, FN, Precision, Recall, F1, Mean IoU, AP@0.50)
    across all evaluation scenes.
    """
    per_class_stats = {
        0: {"tp": 0, "fp": 0, "fn": 0, "ious": [], "scores": [], "matches": []},
        1: {"tp": 0, "fp": 0, "fn": 0, "ious": [], "scores": [], "matches": []},
    }
    scene_logs = []

    for scene_name, img_bgr, gt_objs, split_tag in all_eval_scenes:
        t0 = time.perf_counter()
        dets, n_props = detect_objects_in_image(
            img_bgr,
            model_bundle,
            conf_thresh_fd=0.52,
            conf_thresh_ak=0.52,
            nms_iou=0.32,
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # Save visualized detection image
        vis = draw_detections(img_bgr, dets)
        out_img_path = os.path.join(DET_DIR, f"det_{scene_name}")
        cv2.imwrite(out_img_path, vis)

        # Match detections to ground-truth boxes per class at IoU >= 0.50
        for cid in [0, 1]:
            gts_c = [g["bbox"] for g in gt_objs if g["class_id"] == cid]
            dets_c = sorted([d for d in dets if d["class_id"] == cid], key=lambda d: d["confidence"], reverse=True)
            matched_gt = [False] * len(gts_c)

            for d in dets_c:
                best_iou = 0.0
                best_gi = -1
                for gi, gbox in enumerate(gts_c):
                    if matched_gt[gi]:
                        continue
                    iou = compute_iou(d["bbox"], gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_gi = gi
                per_class_stats[cid]["scores"].append(d["confidence"])
                if best_iou >= 0.50 and best_gi >= 0:
                    matched_gt[best_gi] = True
                    per_class_stats[cid]["tp"] += 1
                    per_class_stats[cid]["ious"].append(best_iou)
                    per_class_stats[cid]["matches"].append(1)
                else:
                    per_class_stats[cid]["fp"] += 1
                    per_class_stats[cid]["matches"].append(0)

            per_class_stats[cid]["fn"] += sum(1 for m in matched_gt if not m)

        scene_logs.append({
            "scene": scene_name,
            "category": split_tag,
            "num_proposals_evaluated": n_props,
            "inference_time_ms": round(infer_ms, 1),
            "ground_truth_count": len(gt_objs),
            "detected_count": len(dets),
            "detections": dets,
        })

    summary = {}
    aps = []
    for cid in [0, 1]:
        st = per_class_stats[cid]
        tp, fp, fn = st["tp"], st["fp"], st["fn"]
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        miou = float(np.mean(st["ious"])) if st["ious"] else 0.0

        # Compute AP@0.50 from ranked scores & binary match flags
        total_gt = tp + fn
        if total_gt > 0 and st["scores"]:
            order = np.argsort(-np.array(st["scores"]))
            matches_sorted = np.array(st["matches"])[order]
            tp_cum = np.cumsum(matches_sorted)
            fp_cum = np.cumsum(1 - matches_sorted)
            rec_curve = tp_cum / float(total_gt)
            prec_curve = tp_cum / np.maximum(1.0, (tp_cum + fp_cum))
            # 101-point interpolated AP
            ap50 = float(np.mean([
                np.max(prec_curve[rec_curve >= r_thr]) if np.any(rec_curve >= r_thr) else 0.0
                for r_thr in np.linspace(0, 1, 101)
            ]))
        else:
            ap50 = 0.0
        aps.append(ap50)
        summary[CLASS_NAMES[cid]] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "mean_iou": round(miou, 4),
            "AP50": round(ap50, 4),
        }

    summary["mAP50"] = round(float(np.mean(aps)), 4)
    return summary, scene_logs


def main():
    data = np.load(DATA_NPZ, allow_pickle=True)
    X = data["X"]
    y = data["y"]
    feature_names = build_feature_names()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.22, random_state=42, stratify=y
    )
    print(f"Train split: {X_train.shape[0]} samples | Test split: {X_test.shape[0]} samples")

    # ------------------------------------------------------------------
    # 1. Hyperparameter Fine-Tuning for Random Forest, Gradient Boosting, & MLP
    # ------------------------------------------------------------------
    print("\n--- Fine-Tuning Model 1: Random Forest Classifier ---")
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1),
        param_distributions={
            "n_estimators": [180, 250, 320],
            "max_depth": [14, 20, None],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", 0.25],
        },
        n_iter=6,
        cv=4,
        scoring="f1_macro",
        random_state=42,
        n_jobs=1,
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    print("Best RF params:", rf_search.best_params_)

    print("--- Fine-Tuning Model 2: HistGradientBoosting Classifier ---")
    hgb_search = RandomizedSearchCV(
        HistGradientBoostingClassifier(random_state=42),
        param_distributions={
            "learning_rate": [0.04, 0.07, 0.10],
            "max_iter": [160, 220],
            "max_leaf_nodes": [23, 31, 45],
            "l2_regularization": [0.1, 0.5, 1.5],
        },
        n_iter=6,
        cv=4,
        scoring="f1_macro",
        random_state=42,
        n_jobs=1,
    )
    hgb_search.fit(X_train, y_train)
    hgb_best = hgb_search.best_estimator_
    print("Best HGB params:", hgb_search.best_params_)

    print("--- Fine-Tuning Model 3: Deep MLP Neural Network ---")
    mlp_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            alpha=1e-3,
            learning_rate_init=1e-3,
            max_iter=180,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=42,
        )),
    ])
    mlp_pipe.fit(X_train, y_train)

    print("--- Building Soft-Voting Fine-Tuned Ensemble ---")
    ensemble = VotingClassifier(
        estimators=[
            ("rf", rf_best),
            ("hgb", hgb_best),
            ("mlp", mlp_pipe),
        ],
        voting="soft",
        weights=[1.2, 1.3, 1.0],
        n_jobs=1,
    )
    ensemble.fit(X_train, y_train)

    models = {
        "Random Forest": rf_best,
        "HistGradientBoosting": hgb_best,
        "MLP Neural Net": mlp_pipe,
        "Fine-Tuned Ensemble": ensemble,
    }

    # ------------------------------------------------------------------
    # 2. Evaluate All 4 Models on Hold-Out Test Set + 5-Fold Stratified CV
    # ------------------------------------------------------------------
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrics_table = {}
    print("\n=== Hold-Out Test & 5-Fold CV Model Comparison ===")
    for name, mdl in models.items():
        y_pred = mdl.predict(X_test)
        y_prob = mdl.predict_proba(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro")
        cv_scores = cross_val_score(mdl, X, y, cv=cv5, scoring="f1_macro", n_jobs=1)
        y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
        roc_auc = float(np.mean([
            auc(*roc_curve(y_test_bin[:, c], y_prob[:, c])[:2]) for c in range(3)
        ]))
        metrics_table[name] = {
            "accuracy": round(float(acc), 4),
            "macro_precision": round(float(prec), 4),
            "macro_recall": round(float(rec), 4),
            "macro_f1": round(float(f1), 4),
            "cv5_f1_mean": round(float(cv_scores.mean()), 4),
            "cv5_f1_std": round(float(cv_scores.std()), 4),
            "macro_roc_auc": round(roc_auc, 4),
        }
        print(
            f"{name:22s} | Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | "
            f"F1={f1:.4f} | 5-Fold CV F1={cv_scores.mean():.4f}±{cv_scores.std():.4f} | AUC={roc_auc:.4f}"
        )

    print("\nDetailed Classification Report (Fine-Tuned Ensemble):")
    y_ens_pred = ensemble.predict(X_test)
    y_ens_prob = ensemble.predict_proba(X_test)
    print(classification_report(
        y_test, y_ens_pred,
        target_names=["Flow Detector", "Allen Key", "Background/Hard-Neg"],
        digits=4,
    ))

    # Refit final production ensemble on 100% of training+test ROI dataset for deployment
    ensemble_full = VotingClassifier(
        estimators=[
            ("rf", rf_best),
            ("hgb", hgb_best),
            ("mlp", mlp_pipe),
        ],
        voting="soft",
        weights=[1.2, 1.3, 1.0],
        n_jobs=1,
    )
    ensemble_full.fit(X, y)

    model_bundle = {
        "best_model": ensemble_full,
        "rf_best_params": rf_search.best_params_,
        "hgb_best_params": hgb_search.best_params_,
        "feature_names": feature_names,
        "class_names": CLASS_NAMES,
        "metrics_table": metrics_table,
    }
    model_save_path = os.path.join(MODEL_DIR, "wika_ml_detector.joblib")
    joblib.dump(model_bundle, model_save_path)
    print(f"Saved trained production ML model bundle to: {model_save_path}")

    # ------------------------------------------------------------------
    # 3. Generate High-Resolution ML Diagnostic Plots
    # ------------------------------------------------------------------
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Plot A: Model Benchmark Bar Chart
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=160)
    mnames = list(metrics_table.keys())
    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "cv5_f1_mean"]
    metric_labels = ["Test Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "5-Fold CV F1"]
    x_pos = np.arange(len(mnames))
    bar_w = 0.15
    palette = ["#2563eb", "#0891b2", "#16a34a", "#ea580c", "#7c3aed"]
    for idx, (mk, ml, col) in enumerate(zip(metric_keys, metric_labels, palette)):
        vals = [metrics_table[m][mk] for m in mnames]
        bars = ax.bar(x_pos + (idx - 2) * bar_w, vals, width=bar_w, label=ml, color=col, alpha=0.9)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.004,
                f"{b.get_height()*100:.1f}%",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", rotation=90
            )
    ax.set_ylim(0.82, 1.045)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(mnames, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title("ML Architecture Benchmark: Flow Detector & Allen Key Classification", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "01_model_comparison_metrics.png"))
    plt.close(fig)

    # Plot B: Confusion Matrix + Precision-Recall Curves + MLP Neural Net Convergence
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=160)

    # Subplot 1: Confusion Matrix
    cm = confusion_matrix(y_test, y_ens_pred)
    cm_norm = cm.astype(float) / np.maximum(1, cm.sum(axis=1, keepdims=True))
    im_cm = axes[0].imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    short_cls = ["Flow Detector", "Allen Key", "Background"]
    axes[0].set_xticks(range(3))
    axes[0].set_yticks(range(3))
    axes[0].set_xticklabels(short_cls, fontsize=9.5, fontweight="bold", rotation=15)
    axes[0].set_yticklabels(short_cls, fontsize=9.5, fontweight="bold")
    axes[0].set_xlabel("Predicted Class", fontweight="bold")
    axes[0].set_ylabel("True Class", fontweight="bold")
    axes[0].set_title("Test Confusion Matrix (Ensemble)", fontsize=11.5, fontweight="bold")
    for r in range(3):
        for c in range(3):
            txt_col = "white" if cm_norm[r, c] > 0.5 else "#0f172a"
            axes[0].text(c, r, f"{cm[r, c]}\n({cm_norm[r, c]*100:.1f}%)", ha="center", va="center", color=txt_col, fontweight="bold")

    # Subplot 2: Precision-Recall Curves
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    cls_colors = ["#16a34a", "#ea580c", "#64748b"]
    for c_idx, (cname, col) in enumerate(zip(short_cls, cls_colors)):
        p_c, r_c, _ = precision_recall_curve(y_test_bin[:, c_idx], y_ens_prob[:, c_idx])
        ap_c = average_precision_score(y_test_bin[:, c_idx], y_ens_prob[:, c_idx])
        axes[1].plot(r_c, p_c, color=col, lw=2.4, label=f"{cname} (AP={ap_c:.4f})")
    axes[1].set_xlabel("Recall", fontweight="bold")
    axes[1].set_ylabel("Precision", fontweight="bold")
    axes[1].set_title("Multi-Class Precision-Recall Curves", fontsize=11.5, fontweight="bold")
    axes[1].set_xlim(0.0, 1.02)
    axes[1].set_ylim(0.5, 1.03)
    axes[1].legend(loc="lower left", frameon=True)

    # Subplot 3: MLP Neural Network Training Loss & Validation Accuracy Curve
    mlp_clf = mlp_pipe.named_steps["mlp"]
    epochs = np.arange(1, len(mlp_clf.loss_curve_) + 1)
    ax3 = axes[2]
    ax3.plot(epochs, mlp_clf.loss_curve_, color="#dc2626", lw=2.3, label="Training Cross-Entropy Loss")
    ax3.set_xlabel("Training Epoch", fontweight="bold")
    ax3.set_ylabel("Training Loss", color="#dc2626", fontweight="bold")
    ax3_twin = ax3.twinx()
    if hasattr(mlp_clf, "validation_scores_") and mlp_clf.validation_scores_:
        ax3_twin.plot(epochs, mlp_clf.validation_scores_, color="#2563eb", lw=2.2, ls="--", label="Validation Accuracy")
        ax3_twin.set_ylabel("Validation Accuracy", color="#2563eb", fontweight="bold")
    ax3.set_title("MLP Neural Network Training Convergence", fontsize=11.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "02_confusion_pr_and_loss.png"))
    plt.close(fig)

    # Plot C: Feature Importance & Modality Analysis (from Fine-Tuned Random Forest)
    importances = rf_best.feature_importances_
    hog_imp = float(importances[:288].sum())
    hsv_imp = float(importances[288:312].sum())
    geom_imp = float(importances[312:].sum())

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160, gridspec_kw={"width_ratios": [1, 1.65]})
    mod_labels = ["HOG Structural\nGradients (288-D)", "Domain Color, Metallic\n& L-Geometry (24-D)", "Spatial HSV\nHistograms (24-D)"]
    mod_vals = [hog_imp, geom_imp, hsv_imp]
    mod_cols = ["#3b82f6", "#f59e0b", "#10b981"]
    wedges, texts, autotexts = axes[0].pie(
        mod_vals, labels=mod_labels, autopct="%1.1f%%", startangle=135, colors=mod_cols,
        textprops={"fontsize": 9.5, "fontweight": "bold"}, wedgeprops={"edgecolor": "white", "linewidth": 2}
    )
    axes[0].set_title("Feature Modality Contribution", fontsize=12, fontweight="bold")

    top_k = 15
    top_idx = np.argsort(importances)[::-1][:top_k][::-1]
    axes[1].barh(
        [feature_names[i] for i in top_idx],
        importances[top_idx],
        color=["#f59e0b" if i >= 312 else ("#10b981" if i >= 288 else "#3b82f6") for i in top_idx],
    )
    axes[1].set_xlabel("Gini Feature Importance", fontweight="bold")
    axes[1].set_title("Top 15 Most Discriminative Features (Flow Detector & Allen Key)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "03_feature_importance_analysis.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Run End-to-End Object Detection Across All 9 Base Images + 2 Multi-Object Scenes
    # ------------------------------------------------------------------
    with open(os.path.join(PROJECT_DIR, "data", "annotations.json"), "r", encoding="utf-8") as f:
        raw_ann = json.load(f)["annotations"]
    with open(os.path.join(SYNTH_DIR, "multi_annotations.json"), "r", encoding="utf-8") as f:
        synth_ann = json.load(f)

    all_eval_scenes = []
    for fn, objs in raw_ann.items():
        tag = "catalog_ref" if fn.startswith("ref_") else "uploaded_photo"
        all_eval_scenes.append((fn, cv2.imread(os.path.join(RAW_DIR, fn)), objs, tag))
    for fn, objs in synth_ann.items():
        all_eval_scenes.append((fn, cv2.imread(os.path.join(SYNTH_DIR, fn)), objs, "multi_object_scene"))

    det_summary, scene_logs = evaluate_object_detection_map(all_eval_scenes, model_bundle)
    print("\n=== Scene-Level Object Detection Performance (IoU >= 0.50) ===")
    print(json.dumps(det_summary, indent=2))
    for sl in scene_logs:
        det_str = ", ".join([f"{d['short_label']} ({d['confidence']*100:.1f}%)" for d in sl["detections"]])
        print(f"  {sl['scene']:34s} | GT={sl['ground_truth_count']} Det={sl['detected_count']} | {sl['inference_time_ms']:5.1f} ms | [{det_str}]")

    full_report = {
        "classifier_metrics": metrics_table,
        "detection_summary_iou50": det_summary,
        "feature_modality_share": {
            "hog_288d": round(hog_imp, 4),
            "spatial_hsv_24d": round(hsv_imp, 4),
            "domain_geometry_24d": round(geom_imp, 4),
        },
        "scene_detections": scene_logs,
    }
    with open(os.path.join(PROJECT_DIR, "outputs", "ml_detection_results.json"), "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    # Create Visual Detection Galleries for Presentation
    # Gallery 1: First 6 uploaded Flow Detector photos (2x3)
    fd_scenes = [
        "scene_01_posters_close.jpg",
        "scene_02_posters_wide.jpg",
        "scene_03_fsfd_board_1.jpg",
        "scene_04_fsfd_board_2.jpg",
        "scene_05_fsfd4_closeup.jpg",
        "scene_06_fsfd_board_3.jpg",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=150)
    for ax, fn in zip(axes.ravel(), fd_scenes):
        im_det = cv2.cvtColor(cv2.imread(os.path.join(DET_DIR, f"det_{fn}")), cv2.COLOR_BGR2RGB)
        ax.imshow(im_det)
        ax.set_title(fn.replace(".jpg", ""), fontsize=11, fontweight="bold")
        ax.axis("off")
    plt.suptitle("ML Model Detections: WIKA Fire Sprinkler Flow Detectors Across Posters, Boards & Close-Ups", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "04_flow_detector_gallery.png"))
    plt.close(fig)

    # Gallery 2: Allen Key Bag + Catalog Refs + Multi-Object Workbench/Board Scenes (2x2)
    ak_multi_scenes = [
        ("scene_07_allen_key_bag.jpg", "Uploaded Allen Key in Caution Bag"),
        ("ref_08_allen_key_catalog.jpg", "Catalog Reference: Allen Key"),
        ("multi_01_workbench_both.jpg", "Multi-Object Workbench: Flow Detector + Allen Key"),
        ("multi_02_board_and_allen_key.jpg", "Multi-Object Display Board: Flow Detector + Allen Key"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 13), dpi=150)
    for ax, (fn, title) in zip(axes.ravel(), ak_multi_scenes):
        im_det = cv2.cvtColor(cv2.imread(os.path.join(DET_DIR, f"det_{fn}")), cv2.COLOR_BGR2RGB)
        ax.imshow(im_det)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.axis("off")
    plt.suptitle("ML Model Detections: Allen Key & Simultaneous Multi-Object Detection", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "05_allen_key_and_multi_object_gallery.png"))
    plt.close(fig)
    print("Generated all visual charts & detection galleries in:", CHART_DIR)


if __name__ == "__main__":
    main()
