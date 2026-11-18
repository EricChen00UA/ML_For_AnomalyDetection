"""Step 0: download the MVTec AD 'metal_nut' category from the Hugging Face mirror.
下載資料：從 Hugging Face 鏡像下載 metal_nut，放到 data/mvtec/metal_nut/（資料夾結構和原版 MVTec AD 相同）。

    python scripts/download_data.py

Manual alternative: download the files from
https://huggingface.co/datasets/MSherbinii/mvtec-ad-metal-nut and put the "metal_nut" folder
(with train/, test/, ground_truth/ inside) into data/mvtec/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "src" importable

from src.config import load_config, resolve  # noqa: E402
from src.data import IMG_EXTS  # noqa: E402

DEFAULT_REPO = "MSherbinii/mvtec-ad-metal-nut"


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


def main():
    parser = argparse.ArgumentParser(description="Download the metal_nut dataset")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--repo-id", default=DEFAULT_REPO, help="Hugging Face dataset repository")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = resolve(cfg["data"]["root"])
    category = cfg["data"]["category"]
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("huggingface_hub is not installed:  pip install huggingface_hub")

    print(f"Downloading {args.repo_id} into {root} ...")
    snapshot_download(repo_id=args.repo_id, repo_type="dataset", local_dir=str(root))
    cat_dir = root / category
    if not (cat_dir / "train").is_dir():
        sys.exit(f"Download finished, but {cat_dir / 'train'} does not exist.\n"
                 f"Expected layout: {root}/<category>/train, test, ground_truth")
    for split in ("train", "test", "ground_truth"):
        print(f"  {split:13s} {count_images(cat_dir / split):4d} images")
    print("Done. Next:  python scripts/step1_check_data.py")


if __name__ == "__main__":
    main()
