#!/usr/bin/env python3
# Conc_project/preprocess.py
from pathlib import Path
from PIL import Image, ImageFile
import imagehash, numpy as np, cv2
from tqdm import tqdm
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw_images"
OUT = ROOT / "preprocess_output"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = (640, 640)
BLUR_THRESHOLD = 100.0
BRIGHTNESS_MIN = 30
BRIGHTNESS_MAX = 240
DEDUP_HASH_DIFF = 6
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

def is_corrupt(p):
    try:
        with Image.open(p) as im:
            im.verify()
        return False
    except:
        return True

def mean_brightness(img):
    return float(np.asarray(img.convert("L")).mean())

def is_blur(path):
    try:
        arr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None: return True
        return cv2.Laplacian(arr, cv2.CV_64F).var() < BLUR_THRESHOLD
    except:
        return True

hashes = {}
kept = 0
stats = {"not_image":0,"corrupt":0,"brightness":0,"blur":0,"duplicate":0,"save_fail":0}

files = sorted([p for p in RAW.iterdir() if p.is_file()])
if not files:
    print("No files in raw_images/. Put files and re-run.")
    raise SystemExit(1)

for p in tqdm(files, desc="Preprocessing"):
    if p.suffix.lower() not in ALLOWED_EXT:
        stats["not_image"] += 1; continue
    if is_corrupt(p):
        stats["corrupt"] += 1; continue
    try:
        img = Image.open(p).convert("RGB")
    except:
        stats["corrupt"] += 1; continue
    b = mean_brightness(img)
    if b < BRIGHTNESS_MIN or b > BRIGHTNESS_MAX:
        stats["brightness"] += 1; continue
    if is_blur(p):
        stats["blur"] += 1; continue
    try:
        h = imagehash.phash(img)
    except:
        h = None
    if h is not None:
        dupe=False
        for hh in list(hashes.keys()):
            if h - hh <= DEDUP_HASH_DIFF:
                dupe=True; break
        if dupe:
            stats["duplicate"] += 1; continue
        hashes[h] = p.name
    try:
        resized = img.resize(TARGET_SIZE, Image.LANCZOS)
        outpath = OUT / (p.stem + ".jpg")
        resized.save(outpath, "JPEG", quality=90)
        kept += 1
    except:
        stats["save_fail"] += 1; continue

print("Done. Kept:", kept)
print("Stats:", stats)
print("Clean images in:", OUT)
