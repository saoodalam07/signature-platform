r"""Add the reviewed missing signature labels to a NEW copy of the dataset (the original is not touched).

    python -m training.apply_label_fixes --data C:\...\signature_dataset_coco ^
        --audit label_audit --decisions C:\Users\DELL\Downloads\decisions.json ^
        --out C:\...\signature_dataset_coco_v2

Only findings you marked "Signature ✓" are added. Without --decisions, --auto-accept 0.6 adds every
"missing label" finding at or above that confidence in train/valid (never in test: test labels are
only changed after a human review, so the scores stay honest).
Images are hard-linked, so the new dataset takes almost no extra disk space.
"""
import argparse
import json
import os
import shutil
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--audit", default="label_audit")
    ap.add_argument("--decisions", default=None)
    ap.add_argument("--auto-accept", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.decisions and a.auto_accept is None:
        raise SystemExit("Give --decisions (from review.html) or --auto-accept 0.6")

    found = json.load(open(os.path.join(a.audit, "candidates.json"), encoding="utf-8"))
    if a.decisions:
        dec = json.load(open(a.decisions, encoding="utf-8"))
        accept = [f for f in found if f["kind"] == "unlabelled" and dec.get(str(f["id"])) == 1]
    else:
        accept = [f for f in found if f["kind"] == "unlabelled" and f["split"] != "test" and f["conf"] >= a.auto_accept]

    added = Counter()
    for split in ("train", "valid", "test"):
        src, dst = os.path.join(a.data, split), os.path.join(a.out, split)
        os.makedirs(dst, exist_ok=True)
        d = json.load(open(os.path.join(src, "_annotations.coco.json"), encoding="utf-8"))
        cat = Counter(x["category_id"] for x in d["annotations"]).most_common(1)[0][0]
        next_id = max((x["id"] for x in d["annotations"]), default=0) + 1
        for f in (f for f in accept if f["split"] == split):
            x1, y1, x2, y2 = f["box"]
            w, h = round(x2 - x1, 1), round(y2 - y1, 1)
            d["annotations"].append({"id": next_id, "image_id": f["image_id"], "category_id": cat,
                                     "bbox": [x1, y1, w, h], "area": round(w * h, 1), "iscrowd": 0,
                                     "segmentation": []})
            next_id += 1
            added[split] += 1
        json.dump(d, open(os.path.join(dst, "_annotations.coco.json"), "w", encoding="utf-8"))
        for im in d["images"]:
            s, t = os.path.join(src, im["file_name"]), os.path.join(dst, im["file_name"])
            if not os.path.exists(t):
                os.makedirs(os.path.dirname(t), exist_ok=True)
                try:
                    os.link(s, t)
                except OSError:
                    shutil.copy2(s, t)
        print(f"  {split:5s}: +{added[split]} labels  ({len(d['annotations'])} boxes now)")
    print(f"New dataset: {os.path.abspath(a.out)}  (+{sum(added.values())} labels)")


if __name__ == "__main__":
    main()
