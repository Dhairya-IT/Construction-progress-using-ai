#!/usr/bin/env python3
# Conc_project/make_type_from_phases.py
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
ROAD_SRC = ROOT / "road_phases_dataset"
BUILD_SRC = ROOT / "building_phases_dataset"
TYPE_ROAD = ROOT / "type_dataset" / "road"
TYPE_BUILD = ROOT / "type_dataset" / "building"
TYPE_ROAD.mkdir(parents=True, exist_ok=True)
TYPE_BUILD.mkdir(parents=True, exist_ok=True)

def copy_all(src, dest):
    c=0
    for p in sorted(src.iterdir()):
        if not p.is_dir(): continue
        # defensive: skip interior_finishing if present
        if p.name.lower() == "interior_finishing":
            continue
        for img in sorted(p.glob("*")):
            if not img.is_file(): continue
            if img.suffix.lower() not in (".jpg",".jpeg",".png"): continue
            dst = dest / img.name
            if dst.exists():
                dst = dest / f"{img.stem}_{p.name}{img.suffix}"
            shutil.copy(img, dst)
            c += 1
    return c

print("Copy road phases -> type_dataset/road ...")
c1 = copy_all(ROAD_SRC, TYPE_ROAD)
print("Copy building phases -> type_dataset/building ...")
c2 = copy_all(BUILD_SRC, TYPE_BUILD)

print(f"Done. Road: {c1} images, Building: {c2} images")
