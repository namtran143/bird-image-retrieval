# Bird Image Retrieval System

A content-based image retrieval (CBIR) project for searching visually similar bird images.  
The system builds an image retrieval pipeline from CUB-200-2011 metadata, extracts visual features, stores metadata and feature vectors, and returns Top-K similar bird images through a desktop GUI.

## Features

- Build a filtered bird image dataset from CUB-200-2011 metadata.
- Crop and resize bird images using bounding boxes.
- Extract multi-tier visual features, including color, texture, shape and algorithmic descriptors.
- Store image metadata and feature paths in SQLite.
- Build a FAISS index for vector similarity search.
- Search visually similar bird images from a Tkinter GUI.
- Provide additional scripts for metadata/database generation and feature-weight tuning.

## Technologies

- Python
- Tkinter
- SQLite
- FAISS
- NumPy, pandas
- scikit-learn, scikit-image
- Pillow, matplotlib

## Project Structure

```text
bird-image-retrieval/
├── bird_search_gui.py                  # Main CBIR search GUI
├── pipeline_dashboard_gui.py            # Pipeline dashboard GUI
├── build_cub_perched_side_dataset.py    # Pipeline entry point
├── filter_and_save_dataset.py           # Dataset filtering helper
├── run_metadata_db.py                   # SQLite/FAISS build and search test
├── run_cnn_models.py                    # Tier-2 embedding generation script
├── tune_feature_weights.py              # Feature weighting helper
├── cub_pipeline/                        # Core pipeline modules
│   ├── metadata.py
│   ├── filtering.py
│   ├── processing.py
│   ├── features.py
│   ├── retrieval_db.py
│   └── pipeline.py
├── requirements.txt
├── requirements.base.txt
└── README.md
```

## Dataset

This repository does **not** include the CUB-200-2011 dataset or generated feature/index files because they are large.

Download the CUB-200-2011 dataset and place it locally using this structure:

```text
bird-image-retrieval/
└── CUB_200_2011/
    └── CUB_200_2011/
        ├── images/
        ├── attributes/
        ├── parts/
        ├── images.txt
        ├── image_class_labels.txt
        ├── classes.txt
        └── bounding_boxes.txt
```

The default dataset path is configured in:

```text
cub_pipeline/config.py
```

Default value:

```python
CUB_ROOT = "./CUB_200_2011/CUB_200_2011"
```

If the dataset is stored in another location, update `CUB_ROOT` before running the pipeline.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For platform-specific requirements, see:

```text
requirements.base.txt
requirements.macos.txt
requirements.linux-cuda.txt
```

## Usage

### 1. Build the processed dataset and retrieval index

```bash
python -m cub_pipeline.pipeline
```

This step filters images, extracts features, builds SQLite metadata and creates a FAISS index.

### 2. Run the search GUI

```bash
python bird_search_gui.py
```

The GUI allows users to choose a query image and view the Top-K visually similar bird images.

## Notes

- This is an academic portfolio project focused on multimedia databases and content-based image retrieval.
- Dataset files, generated features, SQLite databases and FAISS indexes are excluded from GitHub.
- The current implementation focuses on visual feature extraction and vector similarity search rather than deep learning model training.
