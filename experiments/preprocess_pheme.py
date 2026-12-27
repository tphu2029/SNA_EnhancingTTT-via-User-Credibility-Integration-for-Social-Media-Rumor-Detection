"""Tiền xử lý PHEME: đọc dữ liệu gốc, dựng cây trả lời, lưu data/processed/pheme_processed.pkl.

Tải PHEME_veracity.tar.bz2 (46.5 MB) tại https://figshare.com/articles/dataset/6392078, đặt vào data/raw/ (không cần giải nén):

    python experiments/preprocess_pheme.py
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.pheme_parser import cache_processed_dataset, load_cached_dataset, parse_pheme_dir, parse_pheme_tar

ARCHIVE = ROOT / "data/raw/PHEME_veracity.tar.bz2"
FOLDER = ROOT / "data/raw/PHEME_veracity/all-rnr-annotated-threads"
OUTPUT = ROOT / "data/processed/pheme_processed.pkl"


def main():
    parser = argparse.ArgumentParser(description="Tiền xử lý bộ dữ liệu PHEME")
    parser.add_argument("--input", type=Path, help="file nén PHEME, hoặc thư mục all-rnr-annotated-threads đã giải nén")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--force", action="store_true", help="ghi đè cả khi dữ liệu mới có ít luồng hơn file đang có")
    args = parser.parse_args()

    source = args.input or (ARCHIVE if ARCHIVE.exists() else FOLDER)
    if not source.exists():
        sys.exit(f"Không tìm thấy {source}.\nTải PHEME_veracity.tar.bz2 tại https://figshare.com/articles/dataset/6392078 "
                 f"rồi đặt vào {ARCHIVE.parent}")

    print(f"Đang đọc: {source}")
    start = time.time()
    dataset = parse_pheme_dir(str(source)) if source.is_dir() else parse_pheme_tar(str(source))

    # Thư mục giải nén dở sẽ thiếu sự kiện; đừng để nó thay mất một file đầy đủ
    if args.output.exists() and not args.force:
        existing = len(load_cached_dataset(str(args.output)))
        if len(dataset) < existing:
            sys.exit(f"Dừng, chưa ghi gì: dữ liệu vừa đọc có {len(dataset):,} luồng, ít hơn {existing:,} luồng trong {args.output}.\n"
                     "Dữ liệu gốc có thể bị thiếu. Nếu vẫn muốn ghi đè, thêm --force.")

    cache_processed_dataset(dataset, str(args.output))
    print(f"Hoàn thành tiền xử lý trong {time.time() - start:.1f}s.")

    labels = Counter(item["label"] for item in dataset)
    print("\n--- THỐNG KÊ DATASET ĐÃ TIỀN XỬ LÝ ---")
    print(f"Tổng số threads: {len(dataset)}")
    print(f"Non-rumours (0): {labels[0]} | Rumours (1): {labels[1]}")
    print("Phân bố theo từng sự kiện:")
    for event, count in sorted(Counter(item["event"] for item in dataset).items()):
        print(f"  - {event:25s}: {count:5d} threads")


if __name__ == "__main__":
    main()
