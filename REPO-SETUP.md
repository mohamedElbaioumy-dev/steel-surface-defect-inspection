# Repo setup: structure, git commands, LinkedIn line

## 1. Folder structure

This is what the prepared files already assume:

```
steel-surface-defect-inspection/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── steel_defect_pipeline.ipynb
├── docs/
│   ├── pipeline.md
│   └── images/                  # figures, plus make_figures.py that draws them
├── gui_app.py                   # desktop dashboard, run from the repo root
├── dataset/                     # created locally, ignored by git
│   └── archive/
│       ├── crazing/
│       ├── inclusion/
│       ├── patches/
│       ├── pitted_surface/
│       ├── rolled-in_scale/
│       └── scratches/
└── artifacts/                   # created by the notebook, ignored by git
```

- `dataset/` and `artifacts/` exist on his machine only. Neither is committed.
- `gui_app.py` sits at the root because it resolves `artifacts/` and `dataset/` relative to its own location. Moving it into a subfolder means editing `BASE_DIR` in it.

## 2. Git commands

The repo is `steel-surface-defect-inspection`. Run these from the project root after copying the files in.

```bash
# first-time setup, skip if git is already configured on this machine
git config --global user.name "Mohamed Elbaioumy"
git config --global user.email "<the email on his GitHub account>"

cd path/to/project
git init
git branch -M main
git add .
git status                # read the list before committing
git commit -m "Steel surface defect inspection: preprocessing, localization, SVM and ResNet-50 pipelines, offline dashboard"

# create an empty repo on GitHub first (no README, no .gitignore), then:
git remote add origin https://github.com/mohamedElbaioumy-dev/steel-surface-defect-inspection.git
git push -u origin main
```

If he created the GitHub repo with a README or a .gitignore ticked, the first push is rejected as non-fast-forward:

```bash
git pull --rebase origin main
git push -u origin main
```

Before every push, this check should print nothing:

```bash
git ls-files | grep -Ei '\.(zip|h5|keras|pth|pt|ckpt|onnx|pkl|joblib|npz|xml)$|^(dataset|artifacts|demo_test_images|NEU-DET)/'
```

## 3. What must not be committed

- **The dataset.** NEU-DET is third-party material under its own licence, and 1,800 images do not belong in a git history. The README links its source instead. `dataset/` is ignored.
- **`artifacts/`.** The ResNet-50 `.keras` file is around 100 MB on its own, which is GitHub's hard per-file limit, and the `.joblib` models, the `.npz` feature matrices and the figures all regenerate by running the notebook. Ignored.
- **`demo_test_images/`.** Cell 25 copies 18 test images there for the demo. They are dataset images. Ignored.
- **`NEU-DET/` and the `.xml` annotations.** If the dataset is unpacked straight into the repo root instead of under `dataset/`, both the folder and the annotation files must stay out. Both are covered: `NEU-DET/` is ignored, and the pre-push check looks for `.xml` as well.
- **The course report and the lecture material.** Not in the repo, not in the history. If any of it was ever committed, it needs a history rewrite, not just a delete.
- **Absolute local paths.** The notebook uses relative paths only (`dataset/archive`, `artifacts/`), which is why it runs anywhere. Keep it that way; do not paste a `C:\Users\...` path in when testing.
- **Keys and tokens.** There are none in the notebook now. If one is ever pasted into a cell, deleting the cell is not enough, because notebook output and git history keep it: rotate the key.

## 4. What to do with CHANGES.md

`CHANGES.md` records the comment translations and the two markdown corrections. It is a note for the team, not part of the project, so the cleaner choice is not to commit it. Keep it out, or paste it into the commit message or the pull request.

## 5. LinkedIn post line

One line, right after the results paragraph:

> Code and full pipeline on GitHub: https://github.com/mohamedElbaioumy-dev/steel-surface-defect-inspection

Keep it bare, with no build-up before the link. Publish the repo before the post goes live, so the link resolves for anyone who clicks it in the first minute.
