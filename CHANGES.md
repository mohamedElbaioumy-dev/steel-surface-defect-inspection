# What changed in the notebook

This file lists every edit made to the team's notebook. The Python is unchanged: every edit below is a comment, a docstring line, or markdown text. Cell numbers refer to the order in the cleaned notebook.

## Comments translated from Arabic to English

| Cell | Line | New text |
| --- | --- | --- |
| 2 | 10 | `# Fix the random seed so every run reproduces the same results` |
| 2 | 14 | `# Folder for the trained models and results; the GUI and the report load them from here` |
| 4 | 3 | `CLASS_NAMES = [  # the six defect classes` |
| 4 | 34 | `# Check the first image's dimensions to confirm the original size` |
| 6 | 1 | `# Step 1: keep 70% for training and hold 30% aside for validation and test` |
| 6 | 9 | `# Step 2: split that 30% in half, giving 15% validation and 15% test` |
| 6 | 26 | `# Confirm the class balance inside each split` |
| 12 | 6 | `# Build the ORB detector once; reusing it speeds up feature extraction` |
| 12 | 11 | `Extract 58 multi-modal features (LBP + GLCM + intensity + contour geometry + ORB + Canny)` |
| 12 | 12 | `Optionally return the LBP and ORB maps for visualisation and for the GUI` |
| 12 | 37 | `# Quantise to 32 grey levels: faster to compute and less sensitive to noise` |
| 12 | 51 | `features.extend(prop_vals.mean(axis=1).tolist())  # average over the four angles for each distance` |
| 12 | 66 | `contrast_diff = defect_mean - bg_mean  # positive for bright defects (scratches), negative for dark ones (patches)` |
| 12 | 81 | `# Orientation-independent aspect ratio: long side over short side` |
| 12 | 102 | `# Guard against ORB returning zero keypoints` |
| 12 | 126 | `# Build the ORB and LBP images for display` |
| 12 | 139 | `# Quick sanity check on the first image` |
| 13 | 18 | `# Leak-free scaling: fit on the training set only, transform validation and test` |
| 13 | 24 | `# Make sure no NaN or Inf slipped into the matrices` |
| 13 | 27 | `# Save the scaler and the extracted features for the GUI, and to skip re-extraction later` |
| 16 | 51 | `# 3. Full evaluation: accuracy, prediction speed, and the train/validation gap` |
| 16 | 92 | `# Save the models and metrics for the GUI and the Stage 6 comparison` |
| 17 | 26 | `# Print the detailed report for the better of the two ML models` |
| 18 | 1 | `# Use Random Forest importances to show what each feature group contributes` |
| 20 | 6 | `# Fix the TensorFlow seed` |
| 20 | 31 | `# Online augmentation on the training set only, applied before resnet_preprocess` |
| 21 | 1 | `# 1. ResNet-50 backbone with a small classification head built to resist overfitting` |
| 21 | 7 | `base_model.trainable = False  # Phase 1: freeze the whole backbone` |
| 21 | 112 | `# Merge the two training histories, then save the model and the history` |
| 22 | 1 | `# 1. Train vs validation curves, to show the model is not overfitting` |
| 22 | 32 | `# 2. Final evaluation on the unseen test set, plus inference timing` |
| 22 | 33 | `# Warm-up pass before timing, so the first prediction is not counted` |
| 22 | 47 | `# 3. Confusion matrix for ResNet-50` |
| 22 | 72 | `# Save the ResNet-50 metrics for the Stage 6 comparison` |
| 24 | 17 | `# Compare accuracy and macro F1 against inference latency` |
| 24 | 29 | `# Chart 1: accuracy and macro F1 per model` |
| 24 | 45 | `# Chart 2: inference time per image, log scale so the gap is readable` |

## Markdown corrected to match the code

Cell 7, the Stage 2 description, disagreed with the code in two places:

- It described the localization as using **adaptive thresholding**. The code uses **Otsu** with a floor of 30. The bullet now says Otsu, and describes how the top-hat and black-hat responses are actually combined (added, then per-pixel maximum against the background difference).
- It gave severity as **Minor < 3%, Moderate 3-12%, Critical >= 12%**. The code uses **15% and 35%** on the defect area ratio. The bullet now states 15% and 35%.

## Other changes

- **Cell outputs cleared** in every cell. The stored outputs were 4 MB of embedded PNGs and training logs; they carried no local paths or credentials, but they bloat the repository and go stale the moment anyone reruns a cell.
- **Empty trailing cell removed** (an empty code cell at the end).

## Left as it is

- All Python code, including every parameter, is untouched.
- Cell 1 keeps its header lines naming the course and the year. Remove those two lines if you would rather the repository read as coursework.
- Cell 25 copies 18 test images into `demo_test_images/` for a demo. That folder is in `.gitignore`, because those are dataset images and should not be published.


# gui_app.py

Same treatment: comments and the one docstring translated, no code touched. Line numbers are for the file as published.

| Line | New text |
| --- | --- |
| 19 | `# 1. Constants and paths (kept identical to the notebook)` |
| 38 | `# 2. Preprocessing, defect localization and the 58-feature extractor` |
| 39 | `#    (identical to Stages 2 and 3, so the scaler and the SVM see the same features)` |
| 42 | `"""Read an image safely, including paths with non-ASCII characters on Windows."""` |
| 221 | `# Coloured LBP map (Inferno) for the GUI panel` |
| 230 | `# 3. The offline inspection dashboard (CustomTkinter)` |
| 246 | `self._img_refs = {}  # keep image references alive so tkinter does not garbage-collect them` |
| 447 | `# Warm-up pass for ResNet-50, so the first real prediction is not the slow one` |
| 518 | `# 3. Update the four vision panels` |
| 524 | `# 4. Update the inspection report` |

## Other changes to the GUI file

- Nothing else. The Python is byte-identical to what the team ran, including the two accuracy figures printed in the panel headers.

## Notebook header

- Cell 1 no longer names the course and the year. The project title and the dataset line stay. Restore that one line if the team would rather keep it.

## Figures added for the docs

None of these come from the notebook. All four are drawn by `docs/images/make_figures.py`, which imports the notebook's preprocessing and localization functions from `docs/images/_pipeline_ref.py` (verbatim copies of cells 8 and 9) and runs them on six real NEU-DET validation images, one per class.

- `docs/images/pipeline_diagram.png` and `.svg` - the pipeline end to end, with both branches.
- `docs/images/preprocessing_stages.png` - one image after each preprocessing step.
- `docs/images/localization_results.png` - boxes and severity grade for one image per class.
- `docs/images/class_samples.png` - the six classes.

Regenerate with `python docs/images/make_figures.py <folder with the six images>`.

## 7. README hero figure (final pass)

The README's localization slot now holds `docs/images/localization_example.png`, a two-panel figure of the `scratches` validation sample: original beside the detected boxes with the Minor 10.5% grade. Regenerated by `make_figures.py`, not cropped. The six-class grid stays in `docs/pipeline.md` section 7, next to the parameters and the caveats.
