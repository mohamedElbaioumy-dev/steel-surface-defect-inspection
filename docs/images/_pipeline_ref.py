# Verbatim copies of cells 8 and 9 from notebooks/steel_defect_pipeline.ipynb
import cv2
import numpy as np

def preprocess_steel_image(gray_img, target_size=(200, 200)):

    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)

    if gray_img.shape != target_size:
        gray_img = cv2.resize(gray_img, target_size, interpolation=cv2.INTER_AREA)

   
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl_img = clahe.apply(gray_img)

   
    median_img = cv2.medianBlur(cl_img, 3)

   
    bilateral_img = cv2.bilateralFilter(median_img, d=5, sigmaColor=50, sigmaSpace=50)

    return bilateral_img

# print("Preprocessing function 'preprocess_steel_image' is ready!")

def localize_defect_and_severity(gray_img, min_contour_area=45):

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
    elif defect_area_ratio < 35.0:
        severity = "Moderate"
        box_color = (243, 156, 18)    
    else:
        severity = "Critical"
        box_color = (231, 76, 60)     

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
        "morph_response": morph_response,
        "mask": clean_mask,
        "canny": canny_edges,
        "annotated_rgb": annotated_rgb,
        "valid_contours": valid_contours,
        "largest_contour": largest_contour,
        "area_ratio": defect_area_ratio,
        "severity": severity
    }

# print("Upgraded Localization & Severity function is ready!")
