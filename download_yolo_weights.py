# ============================================================
#   Download YOLOv3 Pre-trained Weights
#   KKR GenAI Innovations | https://kkrgenaiinnovations.com/
# ============================================================
# Run this ONCE before running any detection script.
# It downloads ~236 MB of model weights automatically.
#
# Usage:
#   python download_yolo_weights.py
# ============================================================

import os
import urllib.request

YOLO_DIR = "yolo-coco"
os.makedirs(YOLO_DIR, exist_ok=True)

FILES = {
    "yolov3.weights": "https://pjreddie.com/media/files/yolov3.weights",
    "yolov3.cfg":     "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    "coco.names":     "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
}


def download(filename, url):
    dest = os.path.join(YOLO_DIR, filename)
    if os.path.exists(dest):
        print(f"[SKIP]  {filename} already exists.")
        return
    print(f"[DOWN]  Downloading {filename} ...")
    urllib.request.urlretrieve(url, dest, reporthook=progress)
    print(f"\n[OK]    Saved to {dest}")


def progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded * 100 / total_size, 100)
        mb  = downloaded / (1024 * 1024)
        print(f"\r    {pct:5.1f}%  ({mb:.1f} MB)", end="", flush=True)


if __name__ == "__main__":
    print("=" * 55)
    print("  YOLOv3 Weight Downloader")
    print("  KKR GenAI Innovations")
    print("=" * 55)
    for fname, url in FILES.items():
        download(fname, url)
    print("\n[DONE]  All files ready in the 'yolo-coco/' directory.")
    print("        You can now run the detection scripts!")
