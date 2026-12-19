"""Download the LeMat-BulkUnique database shards required by ProtoCSP."""

import argparse
import os

REPO_ID = "LeMaterial/LeMat-BulkUnique"
DEFAULT_OUTPUT_DIR = "lemat_parquet_files"


def main():
    parser = argparse.ArgumentParser(
        prog="protocsp-download",
        description="Download the LeMat-BulkUnique database (unique_pbe "
                    "parquet shards) required by ProtoCSP.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Directory for the parquet files "
                             "(default: ./lemat_parquet_files)")
    args = parser.parse_args()
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit(
            "huggingface_hub is required: pip install huggingface_hub")

    print(f"Downloading LeMat-BulkUnique (unique_pbe) -> {args.output_dir}")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=args.output_dir,
        allow_patterns="*unique_pbe/*.parquet",
    )
    index_dir = os.path.join(args.output_dir, "unique_pbe")
    print(f"Done. ProtoCSP expects the index at '{index_dir}' "
          "(the default --index path when run from this directory).")


if __name__ == "__main__":
    main()
