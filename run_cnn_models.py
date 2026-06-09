import argparse
import os

import numpy as np
import pandas as pd

from cub_pipeline.features import extract_efficientnetv2_embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Tier-2 algorithmic embeddings for the processed dataset.")
    parser.add_argument("--output-dir", default="./dataset_processed", help="Pipeline output directory.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of images for a quick test run (0 = all).")
    parser.add_argument(
        "--allow-missing-torch",
        action="store_true",
        help="Legacy compatibility flag; Torch is not required for the algorithmic pipeline.",
    )
    parser.add_argument(
        "--cub-root",
        default="./CUB_200_2011/CUB_200_2011",
        help="CUB root directory used to fit anatomy priors for AG-SFP.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    metadata_path = os.path.join(output_dir, "metadata.csv")
    images_dir = os.path.join(output_dir, "images")
    features_dir = os.path.join(output_dir, "features")
    os.makedirs(features_dir, exist_ok=True)

    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Khong tim thay metadata: {metadata_path}. Hay chay build_cub_perched_side_dataset.py truoc.")
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"Khong tim thay thu muc anh: {images_dir}.")

    metadata_df = pd.read_csv(metadata_path)
    if args.limit and args.limit > 0:
        metadata_df = metadata_df.head(args.limit).copy()

    print(f"[INFO] So anh dua vao embedding: {len(metadata_df)}")
    cnn_matrix, cnn_img_ids, cnn_filenames, _ = extract_efficientnetv2_embeddings(
        metadata_df=metadata_df,
        images_dir=images_dir,
        require_torch=not args.allow_missing_torch,
        cub_root=args.cub_root,
    )

    embedding_path = os.path.join(features_dir, "tier2_algorithmic_embeddings.npy")
    index_path = os.path.join(features_dir, "tier2_algorithmic_index.csv")
    np.save(embedding_path, cnn_matrix)
    pd.DataFrame({"img_id": cnn_img_ids, "filename": cnn_filenames}).to_csv(index_path, index=False, encoding="utf-8")

    print(f"[OK] Da luu embedding: {embedding_path}")
    print(f"[OK] Da luu index: {index_path}")
    if cnn_matrix.size:
        print(f"[OK] Kich thuoc embedding: {cnn_matrix.shape}")
    else:
        print("[WARN] Khong tao duoc embedding nao.")


if __name__ == "__main__":
    main()
