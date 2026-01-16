#!/usr/bin/env python3
# Conc_project/split_dataset.py
from pathlib import Path
import random, shutil, sys

def split(src_root, out_root, seed=42, ratios=(0.7,0.2,0.1)):
    random.seed(seed)
    src = Path(src_root)
    out = Path(out_root)
    for part in ("train","val","test"):
        (out/part).mkdir(parents=True, exist_ok=True)
    for cls in sorted([d for d in src.iterdir() if d.is_dir()]):
        imgs = [p for p in cls.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")]
        random.shuffle(imgs)
        n = len(imgs)
        n_train = int(n*ratios[0])
        n_val = int(n*ratios[1])
        train_imgs = imgs[:n_train]
        val_imgs = imgs[n_train:n_train+n_val]
        test_imgs = imgs[n_train+n_val:]
        # if test empty, move one from val (small-class handling)
        if len(test_imgs)==0 and len(val_imgs)>1:
            test_imgs = [val_imgs.pop()]
        for part_name, part_list in (("train",train_imgs),("val",val_imgs),("test",test_imgs)):
            out_cls = out/part_name/cls.name
            out_cls.mkdir(parents=True, exist_ok=True)
            for f in part_list:
                dst = out_cls / f.name
                if dst.exists():
                    dst = out_cls / f"{f.stem}_{cls.name}{f.suffix}"
                shutil.copy(f, dst)
        print(f"{cls.name}: total={n} -> train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}")

if __name__=="__main__":
    if len(sys.argv)<3:
        print("usage: python split_dataset.py <source_root> <out_root> [--seed N]"); sys.exit(1)
    src = sys.argv[1]; out = sys.argv[2]; seed = 42
    if "--seed" in sys.argv:
        seed = int(sys.argv[sys.argv.index("--seed")+1])
    split(src, out, seed)
