# The pipeline, stage by stage

This page explains what each stage does, the exact parameters used, and why those values were chosen. It assumes no prior reading of the course or the report.

The order matters. Every stage takes the output of the one before it, and the numbers are tuned for a 200 x 200 grayscale image.

## 1. Grayscale conversion

```python
if gray_img.ndim == 3:
    gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
```

A colour image stores three values per pixel (red, green, blue). A grayscale image stores one: intensity. Steel surface defects show up as changes in brightness, contrast, texture and edges, not as colour, so the two extra channels add computation and noise without adding information.

Two details in that snippet:

- `ndim == 3` guards the conversion. If the image is already single-channel (`ndim == 2`), calling the conversion again would either fail or waste time, so it is skipped.
- `cv2.COLOR_BGR2GRAY`, not RGB. OpenCV reads images in blue-green-red order by default. Using the RGB constant would swap the red and blue channels and produce a slightly wrong intensity.

## 2. Resize to 200 x 200

```python
target_size = (200, 200)
if gray_img.shape != target_size:
    gray_img = cv2.resize(gray_img, target_size, interpolation=cv2.INTER_AREA)
```

Images in the dataset do not all have the same dimensions. A pipeline that compares texture statistics, contour areas or feature vectors between images needs a fixed frame of reference, so every image is resampled to 200 x 200.

**Why 200 x 200.** It balances two competing needs: keep enough detail for small defects to survive, and keep the data small enough to process quickly. At 50 x 50 the fine scratches disappear into single pixels. At 1000 x 1000 the processing cost rises for little gain. 200 x 200 is a working choice, not a universal optimum: it should be re-tested on any new dataset.

**Why `INTER_AREA`.** When shrinking an image, `INTER_AREA` averages over the area of source pixels that map to each new pixel. That suppresses the aliasing and detail loss that other methods produce on downscaling. `INTER_LINEAR` is the general-purpose choice and suits enlarging better; `INTER_CUBIC` is sharper but slower; `INTER_NEAREST` is fastest and produces visible blockiness. Since this pipeline mostly shrinks, `INTER_AREA` is the right default.

**A detail worth knowing.** OpenCV's `resize` takes `(width, height)` while `shape` reports `(height, width)`. With a square target the difference is invisible, but with a non-square target it would silently transpose the image.

**On this dataset.** NEU-DET images are already 200 x 200, so the resize is a no-op for them; the guard skips it. The stage is there for any other source of images, and the rest of the parameters assume its output.

## 3. CLAHE: contrast limited adaptive histogram equalization

```python
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
cl_img = clahe.apply(gray_img)
```

This is the most consequential stage in the preprocessing.

**The problem it solves.** In a photograph of a steel surface, part of the frame is brightly lit and part is in shadow. A defect can be real and still be invisible, because the local contrast around it is too low. Plain histogram equalization fixes contrast for the image as a whole, which does nothing for a dark corner, and can wash out the areas that were already well exposed.

**How CLAHE works.** Three steps:

1. The image is divided into a grid of tiles.
2. Each tile gets its own histogram equalization, computed from that tile alone. This is the "adaptive" part, and it is what recovers detail in poorly lit regions.
3. The amount of contrast gain in each tile is capped (the "contrast limited" part). Without the cap, tiles that are nearly uniform get their noise amplified into visible structure.

**`clipLimit=2.0`** sets that cap. A low value (1.0) is conservative and leaves contrast on the table. A high value (5.0, 10.0) reveals more but amplifies noise, and can produce an unnatural, over-contrasted look. 2.0 is a moderate starting point: enough gain to expose defects, not enough to manufacture texture that is not there.

**`tileGridSize=(8, 8)`** splits the image into 8 columns by 8 rows, so 64 tiles. On a 200 x 200 image each tile is about 25 x 25 pixels. A coarser grid (2 x 2 or 4 x 4) behaves closer to global equalization; a finer grid (16 x 16) adapts harder to small regions and is more likely to amplify noise. 8 x 8 is a common, balanced default.

## 4. Median blur, kernel 3

```python
median_img = cv2.medianBlur(cl_img, 3)
```

CLAHE sharpens everything, including noise, so the next step removes it.

A median filter looks at each pixel's neighbourhood, sorts the values, and replaces the pixel with the middle one. For example, in a 3 x 3 window holding values `10, 12, 11, 13, 255, 14, 12, 11, 13`, sorting gives `10, 11, 11, 12, 12, 13, 13, 14, 255`, and the median is 12. The outlier 255 is simply discarded. An averaging filter would have smeared it across the neighbourhood instead.

That property is why median filtering is the standard tool for salt-and-pepper noise, the isolated white or black pixels that appear randomly on a surface. It also preserves edges better than Gaussian blur, which matters here because an edge is often the defect itself.

**Why 3 and not 5 or 7.** The kernel is the window size: 3 means 3 x 3, nine pixels. Larger kernels remove more noise but also erase small defects, and steel defects can be only a few pixels wide. Kernel 3 is the lightest setting that still removes speckle.

## 5. Bilateral filter

```python
bilateral_img = cv2.bilateralFilter(median_img, d=5, sigmaColor=50, sigmaSpace=50)
```

The median filter removes extreme pixels. The bilateral filter removes the rest of the noise, while keeping the defect boundaries sharp.

**Why not a second blur.** Ordinary smoothing weights neighbouring pixels by distance only, so it averages across edges and softens them. A crack edge, a scratch line, or a sharp intensity step at the rim of a pit is exactly the information the localization stage needs. A Gaussian blur would trade the noise for the edges, which is a bad trade here.

**How it differs.** The bilateral filter weights each neighbour by two factors:

1. **Spatial distance:** how close the neighbour is, as in any blur.
2. **Intensity difference:** how similar its brightness is to the centre pixel.

A neighbour that is close but much brighter or darker contributes little. So pixels on the far side of an edge are excluded from the average, and the edge survives while flat regions still get smoothed.

**The three parameters.**

- `d=5` is the diameter of the neighbourhood searched for each pixel. A small window keeps the smoothing local and the cost low. Raising it to 9 or 15 smooths more but starts to affect fine detail. If `d` is 0 or negative, OpenCV derives the window size from `sigmaSpace` instead.
- `sigmaColor=50` sets how large an intensity difference is still allowed to influence the result. Small values make the filter strict, so only very similar pixels mix. Large values let bigger differences through, which increases smoothing across intensity steps and starts to defeat the edge preservation. 50 is a moderate setting: noise is reduced, real intensity steps are not merged.
- `sigmaSpace=50` sets how far spatial influence reaches. Because `d=5` already limits the window to 5 pixels, a `sigmaSpace` of 50 does not mean a 50 x 50 pixel area is used; the window size caps it.

**Cost.** The bilateral filter is slower than a Gaussian blur, because it evaluates an intensity term for every neighbour. At 200 x 200 the difference is small.

## 6. Why this order

| # | Stage | Purpose |
| --- | --- | --- |
| 1 | Grayscale | one channel instead of three |
| 2 | Resize | one fixed frame for all images |
| 3 | CLAHE | reveal local detail |
| 4 | Median blur | remove extreme, isolated pixels |
| 5 | Bilateral filter | smooth the remaining noise, keep edges |

![Preprocessing stages](images/preprocessing_stages.png)

*The same image after each step, in order. Panels 1 and 2 are identical here because NEU-DET images already arrive at 200 x 200.*

CLAHE comes before the denoising because the point is to expose detail first, then clean up the noise that the contrast boost made visible. Doing it the other way round also works, and there is a real argument for it: CLAHE amplifies whatever noise is already present, so removing noise first leaves CLAHE less to amplify. The order is not a fixed rule; it is a choice that should be compared on the project's own images. That comparison is the honest way to justify it in a report.

## 7. Defect localization

The mask and the contours come from the thresholded morphology response. Canny edges are computed in the same function, but they are not part of the mask: they are returned for the feature stage and for the figures.

- **Top-hat and black-hat**, elliptical kernel 31 x 31. Top-hat keeps bright structures smaller than the kernel; black-hat keeps dark ones. The two responses are **added**, because a scratch is bright and a patch is dark and one sheet can carry either, so both have to register.
- **Background subtraction**, Gaussian blur 51 x 51 and absolute difference. The blurred image is the slow illumination gradient across the plate; the absolute difference keeps everything that departs from it, in either direction.
- **Per-pixel maximum** of the added hat response and the background difference. Taking the maximum keeps a pixel that is a strong defect under either test without doubling its intensity, which would otherwise bias the threshold that follows.
- **Otsu threshold**, floored at 30. Otsu picks the threshold that best separates the two intensity populations, which suits an image of background plus defect. Adaptive thresholding was considered and rejected: it responds to local texture and turns surface grain into defect. The floor of 30 stops Otsu from choosing a threshold so low that noise becomes a defect on a low-contrast image.
- **Opening (kernel 3), then closing (kernel 7)**, both elliptical. Opening removes specks that survived the threshold; closing fills the small holes inside a defect, so one defect does not come back as a ring of fragments.
- **Canny**, thresholds at 0.66 and 1.33 of the image median, which adapts the edge thresholds per image instead of hard-coding them.
- **Contours** from the cleaned mask, external only, keeping those with an area of at least 45 px and sorting them largest first.
- **Severity** from the defect area ratio: the share of the frame that the cleaned mask covers. Minor below 15%, Moderate from 15% to 35%, Critical at 35% and above, each with its own box colour (green, orange, red).
- **Bounding boxes**: up to five contours are drawn. If a contour's bounding box covers more than 85% of the frame, the defect is treated as spanning the whole sheet: the code draws a border around the entire image instead of a box, and stops. When no contour passes the area filter, a thin border is still drawn, so an image is never returned unannotated.

![Localization examples](images/localization_results.png)

*Localization on one image per class, at the parameters above. Where a contour's bounding box covers more than 85% of the frame, the border goes around the whole image: `crazing` and `patches` in this sample.*

These are qualitative examples. The project's measured results are classification accuracy; localization is not scored against the dataset's XML annotations, which the pipeline does not read.

## 8. Parameter summary

| Stage | Parameter | Value |
| --- | --- | --- |
| Resize | target size | 200 x 200 |
| Resize | interpolation | `INTER_AREA` |
| CLAHE | `clipLimit` | 2.0 |
| CLAHE | `tileGridSize` | (8, 8) |
| Median blur | kernel | 3 |
| Bilateral filter | `d` | 5 |
| Bilateral filter | `sigmaColor` | 50 |
| Bilateral filter | `sigmaSpace` | 50 |
| Top-hat / black-hat | kernel | 31 |
| Background subtraction | kernel | 51 |
| Otsu | threshold floor | 30 |
| Opening | kernel | 3 |
| Closing | kernel | 7 |
| Canny | low / high factor | 0.66 / 1.33 of median |
| Contour filter | minimum area | 45 px |
| Bounding boxes | contours drawn | up to 5 |
| Bounding boxes | whole-frame rule | box over 85% of frame |
| Severity | cut-offs on area ratio | 15% / 35% |

## 9. If you change one of these

Every number above was tuned for this dataset at 200 x 200. Changing the resize target invalidates the CLAHE tile size, the morphology kernels and the minimum contour area, because all of them are expressed in pixels. If the images get bigger, the kernels should grow with them. If a new dataset produces too many false positives, raise the contour area filter before touching the classifier: most of those errors start in the localization stage, not in the model.

## 10. Where the desktop app fits

`gui_app.py` at the repository root puts this pipeline behind a CustomTkinter window. It calls the same preprocessing, localization and feature functions, then runs both classifiers, so what it shows is this pipeline and not a separate implementation. It needs three files that the notebook writes:

- `artifacts/feature_scaler.joblib`, the scaler fitted on the training set
- `artifacts/svm_rbf_model.joblib`, the tuned SVM
- `artifacts/resnet50_steel.keras`, the fine-tuned ResNet-50

The app carries its own copy of the code rather than importing it, so a parameter changed here has to be changed there as well. If the two drift apart, the SVM receives a feature vector the scaler never saw, and the predictions become quietly wrong rather than visibly broken.
