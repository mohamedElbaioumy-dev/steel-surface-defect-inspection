import os
import time
import random
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import joblib
import numpy as np
from PIL import Image
import customtkinter as ctk
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

# =========================================================
# 1. Constants and paths (kept identical to the notebook)
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATASET_DIR = BASE_DIR / "dataset" / "archive"

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

ORB_DETECTOR = cv2.ORB_create(nfeatures=500)


# =========================================================
# 2. Preprocessing, defect localization and the 58-feature extractor
#    (identical to Stages 2 and 3, so the scaler and the SVM see the same features)
# =========================================================
def read_grayscale_safe(filepath: str) -> np.ndarray:
    """Read an image safely, including paths with non-ASCII characters on Windows."""
    data = np.fromfile(filepath, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {filepath}")
    return img


def preprocess_steel_image(gray_img: np.ndarray, target_size=(200, 200)) -> np.ndarray:
    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    if gray_img.shape != target_size:
        gray_img = cv2.resize(gray_img, target_size, interpolation=cv2.INTER_AREA)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl_img = clahe.apply(gray_img)
    median_img = cv2.medianBlur(cl_img, 3)
    bilateral_img = cv2.bilateralFilter(median_img, d=5, sigmaColor=50, sigmaSpace=50)
    return bilateral_img


def localize_defect_and_severity(gray_img: np.ndarray, min_contour_area=45) -> dict:
    enhanced = preprocess_steel_image(gray_img)

    kernel_hat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    tophat = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel_hat)
    blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel_hat)
    morph_hat = cv2.add(tophat, blackhat)

    bg_blur = cv2.GaussianBlur(enhanced, (51, 51), 0)
    bg_diff = cv2.absdiff(enhanced, bg_blur)
    morph_response = cv2.max(morph_hat, bg_diff)

    otsu_t, _ = cv2.threshold(morph_response, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    final_t = max(otsu_t, 30)
    _, raw_mask = cv2.threshold(morph_response, final_t, 255, cv2.THRESH_BINARY)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel_open)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel_close)

    med_val = np.median(enhanced)
    low_t = int(max(0, 0.66 * med_val))
    high_t = int(min(255, 1.33 * med_val))
    canny_edges = cv2.Canny(enhanced, low_t, high_t)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_contour_area]
    valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)

    defect_area_ratio = (np.count_nonzero(clean_mask) / clean_mask.size) * 100.0

    if defect_area_ratio < 15.0:
        severity = "Minor"
        box_color = (46, 204, 113)
        sev_hex = "#2ecc71"
    elif defect_area_ratio < 35.0:
        severity = "Moderate"
        box_color = (243, 156, 18)
        sev_hex = "#f39c12"
    else:
        severity = "Critical"
        box_color = (231, 76, 60)
        sev_hex = "#e74c3c"

    annotated_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    h, w = enhanced.shape

    if valid_contours:
        for cnt in valid_contours[:5]:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if (bw * bh) / (w * h) > 0.85:
                cv2.rectangle(annotated_rgb, (2, 2), (w - 3, h - 3), box_color, 2)
                break
            cv2.rectangle(annotated_rgb, (x, y), (x + bw, y + bh), box_color, 2)
        largest_contour = valid_contours[0]
    else:
        largest_contour = None
        cv2.rectangle(annotated_rgb, (4, 4), (w - 5, h - 5), box_color, 1)

    return {
        "enhanced": enhanced,
        "mask": clean_mask,
        "canny": canny_edges,
        "annotated_rgb": annotated_rgb,
        "valid_contours": valid_contours,
        "largest_contour": largest_contour,
        "area_ratio": defect_area_ratio,
        "severity": severity,
        "sev_hex": sev_hex
    }


def extract_features_and_maps(gray_img: np.ndarray):
    loc = localize_defect_and_severity(gray_img)
    enhanced = loc["enhanced"]
    mask = loc["mask"]
    canny = loc["canny"]
    largest_cnt = loc["largest_contour"]
    valid_contours = loc["valid_contours"]
    h, w = enhanced.shape

    features = []

    # 1. Multi-Scale LBP (28)
    lbp_r1 = local_binary_pattern(enhanced, P=8, R=1, method="uniform")
    hist_r1, _ = np.histogram(lbp_r1.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)
    features.extend(hist_r1.tolist())

    lbp_r2 = local_binary_pattern(enhanced, P=16, R=2, method="uniform")
    hist_r2, _ = np.histogram(lbp_r2.ravel(), bins=np.arange(0, 19), range=(0, 18), density=True)
    features.extend(hist_r2.tolist())

    # 2. Rotation-Invariant GLCM (12)
    quantized = (enhanced // 8).astype(np.uint8)
    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True
    )
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        prop_vals = graycoprops(glcm, prop)
        features.extend(prop_vals.mean(axis=1).tolist())

    # 3. Intensity & Contrast (7)
    global_mean = float(enhanced.mean())
    global_std = float(enhanced.std())
    p10, p90 = np.percentile(enhanced, [10, 90])

    mask_bool = mask > 0
    defect_pixels = enhanced[mask_bool]
    bg_pixels = enhanced[~mask_bool]
    defect_mean = float(defect_pixels.mean()) if defect_pixels.size > 0 else global_mean
    bg_mean = float(bg_pixels.mean()) if bg_pixels.size > 0 else global_mean
    contrast_diff = defect_mean - bg_mean
    features.extend([global_mean, global_std, float(p10), float(p90), defect_mean, bg_mean, contrast_diff])

    # 4. Contour Geometry (7)
    area_ratio = float(loc["area_ratio"])
    num_contours = float(len(valid_contours))
    if largest_cnt is not None:
        cnt_area = float(cv2.contourArea(largest_cnt))
        largest_ratio = (cnt_area / (h * w)) * 100.0
        _, _, bw, bh = cv2.boundingRect(largest_cnt)
        aspect_ratio = float(max(bw, bh) / (min(bw, bh) + 1e-6))
        extent = float(cnt_area / (bw * bh + 1e-6))
        hull = cv2.convexHull(largest_cnt)
        solidity = float(cnt_area / (float(cv2.contourArea(hull)) + 1e-6))
        perimeter = float(cv2.arcLength(largest_cnt, True))
        circularity = float((4.0 * np.pi * cnt_area) / (perimeter ** 2 + 1e-6))
    else:
        largest_ratio, aspect_ratio, extent, solidity, circularity = 0.0, 1.0, 0.0, 0.0, 0.0

    features.extend([area_ratio, num_contours, largest_ratio, aspect_ratio, solidity, extent, circularity])

    # 5. ORB & Canny Density (4)
    kps = ORB_DETECTOR.detect(enhanced, None)
    orb_total = float(len(kps))
    if len(kps) > 0:
        kp_in_mask = sum(
            1 for kp in kps
            if 0 <= int(round(kp.pt[1])) < h
            and 0 <= int(round(kp.pt[0])) < w
            and mask[int(round(kp.pt[1])), int(round(kp.pt[0]))] > 0
        )
        orb_in_mask_ratio = float(kp_in_mask / len(kps))
        orb_mean_response = float(np.mean([kp.response for kp in kps]))
    else:
        orb_in_mask_ratio, orb_mean_response = 0.0, 0.0

    canny_density = float(np.count_nonzero(canny) / canny.size)
    features.extend([orb_total, orb_in_mask_ratio, orb_mean_response, canny_density])

    feat_vec = np.nan_to_num(np.array(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Coloured LBP map (Inferno) for the GUI panel
    lbp_norm = cv2.normalize(lbp_r1, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    lbp_color_bgr = cv2.applyColorMap(lbp_norm, cv2.COLORMAP_INFERNO)
    lbp_rgb = cv2.cvtColor(lbp_color_bgr, cv2.COLOR_BGR2RGB)

    return feat_vec, loc, lbp_rgb


# =========================================================
# 3. The offline inspection dashboard (CustomTkinter)
# =========================================================
class SteelInspectorApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Automated Steel Surface Defect Inspection & Severity System")
        self.geometry("1260x760")
        self.minsize(1120, 680)

        self.scaler = None
        self.svm_model = None
        self.resnet_model = None
        self.dataset_samples = self._discover_samples()
        self._img_refs = {}  # keep image references alive so tkinter does not garbage-collect them

        self._build_ui()
        self.after(150, self._load_models)

    def _discover_samples(self):
        if not DATASET_DIR.exists():
            return []
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        return [
            p for p in DATASET_DIR.rglob("*")
            if p.suffix.lower() in exts and p.parent.name.lower() in CLASS_NAMES
        ]

    def _build_ui(self):
        # --- Header Bar ---
        header = ctk.CTkFrame(self, height=70, corner_radius=0)
        header.pack(fill="x", padx=0, pady=0)

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.pack(side="left", padx=20, pady=12)

        ctk.CTkLabel(
            title_box,
            text="Automated Steel Surface Defect Inspection System",
            font=ctk.CTkFont(size=20, weight="bold")
        ).pack(anchor="w")

        self.status_label = ctk.CTkLabel(
            title_box,
            text="Loading saved SVM (RBF) & ResNet-50 models...",
            font=ctk.CTkFont(size=12),
            text_color="#f39c12"
        )
        self.status_label.pack(anchor="w")

        btn_box = ctk.CTkFrame(header, fg_color="transparent")
        btn_box.pack(side="right", padx=20, pady=12)

        self.btn_upload = ctk.CTkButton(
            btn_box,
            text="Upload Steel Image",
            width=170,
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.on_upload_image,
            state="disabled"
        )
        self.btn_upload.pack(side="left", padx=8)

        self.btn_random = ctk.CTkButton(
            btn_box,
            text="Load Random Sample",
            width=170,
            height=38,
            fg_color="#16a085",
            hover_color="#13856e",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.on_random_sample,
            state="disabled"
        )
        self.btn_random.pack(side="left", padx=8)

        # --- Main Body ---
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16, pady=14)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        # Left Side: 4 Synchronized Vision Panels (2x2 Grid)
        panels_frame = ctk.CTkFrame(body, corner_radius=12)
        panels_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        panels_frame.grid_columnconfigure((0, 1), weight=1)
        panels_frame.grid_rowconfigure((0, 1), weight=1)

        self.panel_labels = {}
        panel_specs = [
            ("localized", "1. Defect Localization (Bounding Box)", 0, 0),
            ("mask",      "2. Morphological Isolation Mask",       0, 1),
            ("lbp",       "3. LBP Texture Signature Map",          1, 0),
            ("canny",     "4. Adaptive Canny Edge Map",            1, 1),
        ]

        for key, title, r, c in panel_specs:
            card = ctk.CTkFrame(panels_frame, corner_radius=10, fg_color="#1b1f24")
            card.grid(row=r, column=c, sticky="nsew", padx=10, pady=10)
            ctk.CTkLabel(
                card, text=title, font=ctk.CTkFont(size=13, weight="bold"), text_color="#dcdde1"
            ).pack(pady=(10, 6))

            img_lbl = ctk.CTkLabel(card, text="No Image Loaded", text_color="#7f8fa6")
            img_lbl.pack(expand=True, fill="both", padx=10, pady=(0, 10))
            self.panel_labels[key] = img_lbl

        # Right Side: Industrial Inspection Report
        report_frame = ctk.CTkFrame(body, corner_radius=12)
        report_frame.grid(row=0, column=1, sticky="nsew")

        ctk.CTkLabel(
            report_frame,
            text="INSPECTION REPORT",
            font=ctk.CTkFont(size=17, weight="bold")
        ).pack(pady=(16, 4))

        self.file_info_label = ctk.CTkLabel(
            report_frame,
            text="Select or upload a steel surface image to inspect.",
            font=ctk.CTkFont(size=12),
            text_color="#95a5a6",
            wraplength=360
        )
        self.file_info_label.pack(pady=(0, 12), padx=14)

        # Card A: Severity & Area Ratio
        sev_card = ctk.CTkFrame(report_frame, corner_radius=10, fg_color="#1b1f24")
        sev_card.pack(fill="x", padx=16, pady=6)
        ctk.CTkLabel(
            sev_card, text="Defect Severity & Area Ratio", font=ctk.CTkFont(size=13, weight="bold"), text_color="#a4b0be"
        ).pack(anchor="w", padx=14, pady=(10, 2))

        self.severity_badge = ctk.CTkLabel(
            sev_card, text="—", font=ctk.CTkFont(size=22, weight="bold"), text_color="#ecf0f1"
        )
        self.severity_badge.pack(anchor="w", padx=14, pady=(0, 2))

        self.area_detail_label = ctk.CTkLabel(
            sev_card, text="Defect Coverage: — | Contours Detected: —", font=ctk.CTkFont(size=12), text_color="#bdc3c7"
        )
        self.area_detail_label.pack(anchor="w", padx=14, pady=(0, 10))

        # Card B: ResNet-50 (Deep Learning)
        dl_card = ctk.CTkFrame(report_frame, corner_radius=10, fg_color="#1b1f24")
        dl_card.pack(fill="x", padx=16, pady=6)
        ctk.CTkLabel(
            dl_card, text="Deep Learning Track — ResNet-50 (Test Acc: 99.63%)",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#1dd1a1"
        ).pack(anchor="w", padx=14, pady=(10, 2))

        self.dl_pred_label = ctk.CTkLabel(
            dl_card, text="Prediction: —", font=ctk.CTkFont(size=18, weight="bold")
        )
        self.dl_pred_label.pack(anchor="w", padx=14)

        self.dl_conf_bar = ctk.CTkProgressBar(dl_card, height=12, progress_color="#10ac84")
        self.dl_conf_bar.set(0)
        self.dl_conf_bar.pack(fill="x", padx=14, pady=(6, 4))

        self.dl_meta_label = ctk.CTkLabel(
            dl_card, text="Confidence: — | Inference: —", font=ctk.CTkFont(size=12), text_color="#bdc3c7"
        )
        self.dl_meta_label.pack(anchor="w", padx=14, pady=(0, 10))

        # Card C: SVM RBF (Classical ML)
        ml_card = ctk.CTkFrame(report_frame, corner_radius=10, fg_color="#1b1f24")
        ml_card.pack(fill="x", padx=16, pady=6)
        ctk.CTkLabel(
            ml_card, text="Classical ML Track — SVM RBF (Test Acc: 98.15%)",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#54a0ff"
        ).pack(anchor="w", padx=14, pady=(10, 2))

        self.ml_pred_label = ctk.CTkLabel(
            ml_card, text="Prediction: —", font=ctk.CTkFont(size=18, weight="bold")
        )
        self.ml_pred_label.pack(anchor="w", padx=14)

        self.ml_conf_bar = ctk.CTkProgressBar(ml_card, height=12, progress_color="#2e86de")
        self.ml_conf_bar.set(0)
        self.ml_conf_bar.pack(fill="x", padx=14, pady=(6, 4))

        self.ml_meta_label = ctk.CTkLabel(
            ml_card, text="Confidence: — | SVM Inference: —", font=ctk.CTkFont(size=12), text_color="#bdc3c7"
        )
        self.ml_meta_label.pack(anchor="w", padx=14, pady=(0, 10))

        # Card D: Model Consensus Verdict
        verdict_card = ctk.CTkFrame(report_frame, corner_radius=10, fg_color="#1b1f24")
        verdict_card.pack(fill="x", padx=16, pady=6)
        ctk.CTkLabel(
            verdict_card, text="Dual-Track Consensus Status", font=ctk.CTkFont(size=12, weight="bold"), text_color="#a4b0be"
        ).pack(anchor="w", padx=14, pady=(10, 2))

        self.consensus_label = ctk.CTkLabel(
            verdict_card, text="Awaiting inspection...", font=ctk.CTkFont(size=14, weight="bold"), text_color="#ecf0f1"
        )
        self.consensus_label.pack(anchor="w", padx=14, pady=(0, 10))

    def _load_models(self):
        try:
            scaler_path = ARTIFACTS_DIR / "feature_scaler.joblib"
            svm_path = ARTIFACTS_DIR / "svm_rbf_model.joblib"
            dl_path = ARTIFACTS_DIR / "resnet50_steel.keras"

            for p in [scaler_path, svm_path, dl_path]:
                if not p.exists():
                    raise FileNotFoundError(f"Missing artifact: {p}")

            self.scaler = joblib.load(scaler_path)
            self.svm_model = joblib.load(svm_path)
            self.resnet_model = tf.keras.models.load_model(dl_path)

            # Warm-up pass for ResNet-50, so the first real prediction is not the slow one
            dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
            _ = self.resnet_model.predict(dummy, verbose=0)

            self.status_label.configure(
                text="System Ready (Offline Mode) — SVM (RBF) + ResNet-50 Loaded",
                text_color="#2ecc71"
            )
            self.btn_upload.configure(state="normal")
            if self.dataset_samples:
                self.btn_random.configure(state="normal")
        except Exception as exc:
            self.status_label.configure(text=f"Model load error: {exc}", text_color="#e74c3c")
            messagebox.showerror("Load Error", f"Failed to load models from 'artifacts/':\n{exc}")

    def _set_panel_image(self, key: str, img_array: np.ndarray):
        if img_array.ndim == 2:
            pil_img = Image.fromarray(img_array).convert("RGB")
        else:
            pil_img = Image.fromarray(img_array)

        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(255, 255))
        self._img_refs[key] = ctk_img
        self.panel_labels[key].configure(image=ctk_img, text="")

    def on_upload_image(self):
        filepath = filedialog.askopenfilename(
            title="Select Steel Surface Image",
            initialdir=str(DATASET_DIR if DATASET_DIR.exists() else BASE_DIR),
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if filepath:
            self.run_inspection(filepath)

    def on_random_sample(self):
        if not self.dataset_samples:
            return
        sample_path = random.choice(self.dataset_samples)
        self.run_inspection(str(sample_path), ground_truth=sample_path.parent.name.lower())

    def run_inspection(self, filepath: str, ground_truth: str = None):
        try:
            raw_gray = read_grayscale_safe(filepath)

            # 1. Localization + Feature Extraction + SVM Inference
            t_feat0 = time.perf_counter()
            feat_vec, loc, lbp_rgb = extract_features_and_maps(raw_gray)
            feat_ms = (time.perf_counter() - t_feat0) * 1000.0

            t_svm0 = time.perf_counter()
            feat_scaled = self.scaler.transform(feat_vec.reshape(1, -1))
            svm_probs = self.svm_model.predict_proba(feat_scaled)[0]
            svm_ms = (time.perf_counter() - t_svm0) * 1000.0

            svm_idx = int(np.argmax(svm_probs))
            svm_class = CLASS_NAMES[svm_idx]
            svm_conf = float(svm_probs[svm_idx])

            # 2. ResNet-50 Inference
            resized = cv2.resize(raw_gray, (224, 224), interpolation=cv2.INTER_CUBIC)
            rgb_224 = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB).astype(np.float32)
            batch_dl = resnet_preprocess(np.expand_dims(rgb_224, axis=0))

            t_dl0 = time.perf_counter()
            dl_probs = self.resnet_model.predict(batch_dl, verbose=0)[0]
            dl_ms = (time.perf_counter() - t_dl0) * 1000.0

            dl_idx = int(np.argmax(dl_probs))
            dl_class = CLASS_NAMES[dl_idx]
            dl_conf = float(dl_probs[dl_idx])

            # 3. Update the four vision panels
            self._set_panel_image("localized", loc["annotated_rgb"])
            self._set_panel_image("mask", loc["mask"])
            self._set_panel_image("lbp", lbp_rgb)
            self._set_panel_image("canny", loc["canny"])

            # 4. Update the inspection report
            fname = Path(filepath).name
            gt_text = f"  |  Ground Truth: {ground_truth.upper()}" if ground_truth else ""
            self.file_info_label.configure(text=f"File: {fname}{gt_text}")

            self.severity_badge.configure(
                text=f"{loc['severity'].upper()} ({loc['area_ratio']:.2f}%)",
                text_color=loc["sev_hex"]
            )
            self.area_detail_label.configure(
                text=f"Defect Coverage: {loc['area_ratio']:.2f}%  |  Contours Detected: {len(loc['valid_contours'])}"
            )

            self.dl_pred_label.configure(text=f"{dl_class.upper()}")
            self.dl_conf_bar.set(dl_conf)
            self.dl_meta_label.configure(
                text=f"Confidence: {dl_conf * 100:.2f}%  |  Inference: {dl_ms:.1f} ms"
            )

            self.ml_pred_label.configure(text=f"{svm_class.upper()}")
            self.ml_conf_bar.set(svm_conf)
            self.ml_meta_label.configure(
                text=f"Confidence: {svm_conf * 100:.2f}%  |  SVM: {svm_ms:.2f} ms (Feat: {feat_ms:.1f} ms)"
            )

            if dl_class == svm_class:
                self.consensus_label.configure(
                    text=f"AGREED — Confirmed '{dl_class.upper()}'",
                    text_color="#2ecc71"
                )
            else:
                self.consensus_label.configure(
                    text=f"DISAGREEMENT — DL: {dl_class.upper()} vs ML: {svm_class.upper()} (Review)",
                    text_color="#f39c12"
                )

        except Exception as exc:
            messagebox.showerror("Inspection Error", f"Failed to process image:\n{exc}")


if __name__ == "__main__":
    app = SteelInspectorApp()
    app.mainloop()