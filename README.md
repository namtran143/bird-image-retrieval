# Bird Image Retrieval System

A content-based image retrieval (CBIR) project for searching visually similar bird images. The system processes bird images, extracts visual features, stores image metadata and feature vectors, then returns Top-K similar images through a desktop GUI.

## Main Features

- Build a filtered bird image dataset from CUB-200-2011 metadata.
- Preprocess images using bounding boxes and resize/crop logic.
- Extract multi-tier visual features, including color, texture, shape and algorithmic descriptors.
- Store image metadata and feature paths in SQLite.
- Build a FAISS index for vector similarity search.
- Provide a Tkinter-based GUI for querying bird images and viewing Top-K results.

## Technologies

- Python
- Tkinter
- SQLite
- FAISS
- NumPy, pandas, scikit-learn, scikit-image
- Pillow, matplotlib

## Project Structure

```text
bird-image-retrieval/
├── bird_search_gui.py                 # Main search GUI
├── pipeline_dashboard_gui.py           # Pipeline/dashboard GUI
├── build_cub_perched_side_dataset.py   # Dataset building entry point
├── filter_and_save_dataset.py          # Filtering helper script
├── run_metadata_db.py                  # Metadata/database script
├── tune_feature_weights.py             # Feature weighting helper
├── cub_pipeline/                       # Core pipeline modules
│   ├── metadata.py
│   ├── filtering.py
│   ├── processing.py
│   ├── features.py
│   ├── retrieval_db.py
│   └── pipeline.py
├── requirements.txt
└── README.md
```

## Dataset

This repository does **not** include the CUB-200-2011 dataset or generated feature files because they are large. Download the dataset from Kaggle:

https://www.kaggle.com/datasets/wenewone/cub2002011

After downloading, extract the dataset locally and configure the dataset path according to the scripts/configuration in the project.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate    # macOS/Linux
pip install -r requirements.txt
```

## Usage

Build/process the dataset first, then run the GUI:

```bash
python -m cub_pipeline.pipeline
python bird_search_gui.py
```

Depending on the local dataset path and generated files, you may need to update the configuration before running the full pipeline.

## Notes

This is an academic project focused on multimedia database and image retrieval. The repository contains the source code and pipeline structure; dataset files and generated indexes are excluded from GitHub for size and licensing reasons.
