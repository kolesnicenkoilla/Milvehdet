# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
from PIL import Image


def dhash(path, size=8):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


def group_duplicates(paths, thr=6):
    hs = np.stack([np.unpackbits(dhash(p)) for p in paths])  # N x 64
    parent = list(range(len(paths)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(paths)):
        d = (hs[i + 1:] != hs[i]).sum(1)
        for j in np.nonzero(d <= thr)[0]:
            ri, rj = find(i), find(i + 1 + j)
            if ri != rj:
                parent[rj] = ri
    groups = defaultdict(list)
    for i in range(len(paths)):
        groups[find(i)].append(i)
    return list(groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--target", type=int, default=1000, help="кількість зображень у підмножині (0 = всі)")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hash-thr", type=int, default=6)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    ann = json.load(open(os.path.join(a.root, "annotations.json"), encoding="utf-8"))
    imgs = ann["images"]
    groups = group_duplicates([os.path.join(a.root, i["file"]) for i in imgs], a.hash_thr)
    print(f"зображень: {len(imgs)}, груп після об'єднання дублікатів: {len(groups)}")

    def gcls(g):
        return Counter(b[4] for i in g for b in imgs[i]["boxes"])

    # ---- 1. Збалансований відбір підмножини ----
    if a.target and a.target < len(imgs):
        by_cls = defaultdict(list)
        for gi, g in enumerate(groups):
            for c in gcls(g):
                by_cls[c].append(gi)
        for c in by_cls:
            rnd.shuffle(by_cls[c])
        chosen, cnt, n_img = set(), Counter(), 0
        while n_img < a.target:
            # клас з найменшою кількістю вже відібраних об'єктів, для якого ще є групи
            avail = [c for c in by_cls if any(gi not in chosen for gi in by_cls[c])]
            if not avail:
                break
            c = min(avail, key=lambda k: cnt[k])
            gi = next(gi for gi in by_cls[c] if gi not in chosen)
            chosen.add(gi)
            cnt.update(gcls(groups[gi]))
            n_img += len(groups[gi])
        groups = [groups[gi] for gi in sorted(chosen)]

    # ---- 2. Стратифіковане розбиття груп ----
    rnd.shuffle(groups)
    # спершу розподіляємо групи з рідкісними класами, щоб вони були в усіх частинах
    total = Counter()
    for g in groups:
        total.update(gcls(g))
    groups.sort(key=lambda g: min((total[c] for c in gcls(g)), default=1e9))
    names = ["train", "val", "test"]
    split = {n: [] for n in names}
    scnt = {n: Counter() for n in names}
    n_all = sum(len(g) for g in groups)
    for g in groups:
        gc = gcls(g)
        # дефіцит частини: наскільки вона недобирає до цільової частки зображень і класів
        def deficit(k):
            r = a.ratios[names.index(k)]
            img_def = r - len(split[k]) / max(1, n_all)
            cls_def = sum(r - scnt[k][c] / max(1, total[c]) for c in gc) / max(1, len(gc))
            return img_def + cls_def
        k = max(names, key=deficit)
        split[k].extend(g)
        scnt[k].update(gc)

    out = {k: sorted(v) for k, v in split.items()}
    with open(os.path.join(a.root, "splits.json"), "w") as fh:
        json.dump(out, fh)
    stats = {k: {"images": len(v), "objects": dict(sorted(scnt[k].items()))} for k, v in out.items()}
    with open(os.path.join(a.root, "split_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    for k in names:
        print(k, stats[k])


if __name__ == "__main__":
    main()
