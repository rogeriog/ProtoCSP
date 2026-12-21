"""Download the LeMat database shards required by ProtoCSP.

Default since 1.4.0: LeMat-Bulk, ``compatible_pbe`` configuration (previously LeMat-BulkUnique,
``unique_pbe``).

Why the default changed. LeMat-BulkUnique is a de-duplicated subset of LeMat-Bulk
(``compatible_pbe`` + ``non_compatible``), but the de-duplication removed many experimentally
established phases without keeping a same-fingerprint representative: 44% of Materials Project
entries are absent (vs. 12% of Alexandria, 21% of OQMD), including mp-34202 (R-3m Bi2Te3),
mp-1367 (Fm-3m Mg2Si), mp-2646 (P-3m1 Mg3Sb2), mp-1317 (CoSb3) and mp-924129 (half-Heusler
ZrNiSn with the correct site ordering). On 19 textbook thermoelectrics, ProtoCSP with LeMat
curation returned the reported space group for 14 on compatible_pbe against 7 on unique_pbe;
adding ``non_compatible`` (OQMD calculations flagged for spin-polarisation/pseudopotential
inconsistencies) lowered it to 12. Structures duplicated across sources are harmless: candidates
are de-duplicated after ranking, and agreeing duplicates make the cross-source check of the LeMat
curation more reliable.

``--subset unique_pbe`` restores the previous database.
"""

import argparse
import os

SUBSETS = {
    # subset name -> (Hugging Face dataset, folder inside it)
    "compatible_pbe": ("LeMaterial/LeMat-Bulk", "compatible_pbe"),
    "unique_pbe": ("LeMaterial/LeMat-BulkUnique", "unique_pbe"),
}
DEFAULT_SUBSET = "compatible_pbe"
DEFAULT_OUTPUT_DIR = "lemat_parquet_files"
# Kept for backwards compatibility of imports.
REPO_ID = SUBSETS[DEFAULT_SUBSET][0]


def main():
    parser = argparse.ArgumentParser(
        prog="protocsp-download",
        description="Download the LeMat database parquet shards required by ProtoCSP "
                    "(default: LeMat-Bulk compatible_pbe, ~3 GB).")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Directory for the parquet files "
                             "(default: ./lemat_parquet_files)")
    parser.add_argument("--subset", choices=sorted(SUBSETS), default=DEFAULT_SUBSET,
                        help="compatible_pbe (default): LeMat-Bulk, all cross-compatible PBE entries. "
                             "unique_pbe: LeMat-BulkUnique, the de-duplicated subset used up to 1.3.x, "
                             "which lacks many experimentally reported phases.")
    args = parser.parse_args()
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit(
            "huggingface_hub is required: pip install huggingface_hub")

    repo_id, folder = SUBSETS[args.subset]
    print(f"Downloading {repo_id} ({folder}) -> {args.output_dir}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=args.output_dir,
        allow_patterns=f"{folder}/*.parquet",
    )
    index_dir = os.path.join(args.output_dir, folder)
    if args.subset == DEFAULT_SUBSET:
        print(f"Done. ProtoCSP expects the index at '{index_dir}' "
              "(the default --index path when run from this directory).")
    else:
        print(f"Done. Pass --index {index_dir} to protocsp.")


if __name__ == "__main__":
    main()
