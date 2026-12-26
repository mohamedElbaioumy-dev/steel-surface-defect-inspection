# Dataset

The dataset is **not** in this repository.

This project uses the **NEU Surface Defect Database** (NEU-DET): 1,800 grayscale images, 200 x 200, six defect classes (crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches), 300 images per class, with an XML annotation per image. It is published on IEEE DataPort under a CC BY licence (DOI 10.21227/j84r-f770).

## How to place it

Download it from its original source and unpack it so the tree looks like this:

```
dataset/
└── archive/
    └── NEU-DET/
        ├── train/
        │   ├── annotations/        # XML, one per image
        │   └── images/<class>/*.jpg
        └── validation/
            ├── annotations/
            └── images/<class>/*.jpg
```

Then set `DATASET_ROOT` in cell 4 of `notebooks/steel_defect_pipeline.ipynb` to that `dataset/archive/NEU-DET` path. It is the only path you need to change.

## Two things worth knowing

- The XML annotations are **never read** by the code. Class labels come from the folder names, and localization is computed from the image itself.
- The `train/` and `validation/` folders are only containers. The notebook re-splits all 1,800 images itself at 70 / 15 / 15 with a fixed seed, and the published numbers come from that split.
