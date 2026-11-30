r"""Label audit: find signatures that are in the images but NOT in the labels (and the reverse).

Runs the trained detector over the dataset at a low threshold and compares with the ground truth:
  * "unlabelled" - the model sees a signature where no label exists  -> probably a missing label
  * "missed"     - a label exists but the model finds nothing there   -> a hard example or a bad label

Writes, in --out:
  candidates.json   every finding (split, file, box, confidence, crop)
  crops/            a small picture of each finding with the box drawn on it
  review.html       open in Chrome, accept/reject each finding, then "Download decisions"

    python -m training.find_missing_labels --data C:\...\signature_dataset_coco ^
        --weights runs_rfdetr\signature_rfdetr_large\checkpoint_best_total.pth --resolution 576
    (quick try first:  add  --limit 300)

Then apply the reviewed fixes with training.apply_label_fixes.
"""
import argparse
import html
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def inside(a, b):
    """Share of box a that lies inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def compare(preds, gts, iou_thr=0.3):
    """preds: [(x1,y1,x2,y2,conf)], gts: [(x1,y1,x2,y2)] -> (unlabelled preds, missed gts)."""
    unlabelled = [p for p in preds
                  if all(iou(p[:4], g) < iou_thr and inside(p[:4], g) < 0.6 and inside(g, p[:4]) < 0.6 for g in gts)]
    missed = [g for g in gts if all(iou(p[:4], g) < iou_thr for p in preds)]
    return unlabelled, missed


def save_crop(img, box, path, colour):
    from PIL import ImageDraw
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    pad = max(w, h) * 0.6 + 20
    c = img.crop((max(0, x1 - pad), max(0, y1 - pad), min(img.width, x2 + pad), min(img.height, y2 + pad))).convert("RGB")
    ox, oy = max(0, x1 - pad), max(0, y1 - pad)
    d = ImageDraw.Draw(c)
    d.rectangle((x1 - ox, y1 - oy, x2 - ox, y2 - oy), outline=colour, width=max(2, int(min(c.size) / 120)))
    c.thumbnail((360, 260))
    c.save(path, "JPEG", quality=82)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--resolution", type=int, default=576)
    ap.add_argument("--threshold", type=float, default=0.25, help="low on purpose, to catch faint signatures")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--limit", type=int, default=None, help="images per split, for a quick try")
    ap.add_argument("--sample-train", type=int, default=None,
                    help="audit only the same random train images that train_detector --train-limit N uses")
    ap.add_argument("--sample-valid", type=int, default=None, help="same, for --valid-limit N")
    ap.add_argument("--out", default="label_audit")
    ap.add_argument("--review-only", action="store_true", help="only rebuild review.html from candidates.json")
    a = ap.parse_args()
    if a.review_only:
        write_review(json.load(open(os.path.join(a.out, "candidates.json"))), os.path.join(a.out, "review.html"))
        print("review.html rebuilt"); return

    from PIL import Image
    from sigplatform.ml.models import Detector

    os.makedirs(os.path.join(a.out, "crops"), exist_ok=True)
    det = Detector(a.weights, a.resolution)
    found, n_done, t0 = [], 0, time.time()
    for split in a.splits:
        ann_path = os.path.join(a.data, split, "_annotations.coco.json")
        d = json.load(open(ann_path, encoding="utf-8"))
        by_img = {}
        for an in d["annotations"]:
            x, y, w, h = an["bbox"]
            by_img.setdefault(an["image_id"], []).append((x, y, x + w, y + h))
        images = d["images"]
        sample = {"train": a.sample_train, "valid": a.sample_valid}.get(split)
        if sample and sample < len(images):   # identical to make_subset(): random.Random(0).sample
            import random
            images = random.Random(0).sample(images, sample)
        if a.limit:
            images = images[: a.limit]
        for im in images:
            path = os.path.join(a.data, split, im["file_name"])
            try:
                img = Image.open(path).convert("RGB")
            except Exception as e:  # unreadable file: report and continue
                print("skip", path, e)
                continue
            preds = det(img, a.threshold)
            unl, mis = compare(preds, by_img.get(im["id"], []), a.iou)
            for kind, boxes in (("unlabelled", unl), ("missed", mis)):
                for b in boxes:
                    n = len(found)
                    crop = f"crops/{n:06d}.jpg"
                    save_crop(img, b[:4], os.path.join(a.out, crop), "#E8590C" if kind == "unlabelled" else "#1F5FAD")
                    found.append({"id": n, "kind": kind, "split": split, "file_name": im["file_name"],
                                  "image_id": im["id"], "box": [round(v, 1) for v in b[:4]],
                                  "conf": round(b[4], 3) if kind == "unlabelled" else None, "crop": crop})
            n_done += 1
            if n_done % 200 == 0:
                rate = n_done / (time.time() - t0)
                print(f"  {n_done} images  {len(found)} findings  ({rate:.1f} img/s)")
    json.dump(found, open(os.path.join(a.out, "candidates.json"), "w"), indent=1)
    write_review(found, os.path.join(a.out, "review.html"))
    u = sum(f["kind"] == "unlabelled" for f in found)
    print(f"\nDone: {n_done} images, {u} likely missing labels, {len(found) - u} labelled boxes the model missed.")
    print(f"Open {os.path.abspath(os.path.join(a.out, 'review.html'))} in Chrome to review.")


def write_review(found, path):
    cards = "".join(
        f'<figure class="c" data-id="{f["id"]}" data-split="{f["split"]}" data-kind="{f["kind"]}" data-conf="{f["conf"] or 0}">'
        f'<img loading="lazy" src="{f["crop"]}" alt="">'
        f'<figcaption><b>{"missing label" if f["kind"] == "unlabelled" else "model missed"}</b>'
        f'{" · %.2f" % f["conf"] if f["conf"] is not None else ""}<br><small>{html.escape(f["split"])} / {html.escape(f["file_name"])}</small></figcaption>'
        f'<div class="b"><button data-v="1">Signature ✓</button><button data-v="0">Not one ✗</button></div></figure>'
        for f in found)
    page = """<!doctype html><meta charset="utf-8"><title>Label audit</title>
<style>body{font:14px system-ui,sans-serif;margin:0;background:#f4f5f7;color:#172033}
header{position:sticky;top:0;background:#fff;padding:12px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;box-shadow:0 1px 3px #0002;z-index:1}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px;padding:16px}
.c{margin:0;background:#fff;border-radius:8px;padding:8px;border:3px solid transparent}.c img{width:100%;height:170px;object-fit:contain;background:#eee;border-radius:4px}
.c figcaption{margin:6px 0;word-break:break-all}.c[data-d="1"]{border-color:#2f9e5b}.c[data-d="0"]{border-color:#c0392b;opacity:.55}
.b{display:flex;gap:6px}.b button,header button,select{font:inherit;padding:6px 10px;border-radius:6px;border:1px solid #ccd;background:#fff;cursor:pointer}
header button.p{background:#2457c5;color:#fff;border-color:#2457c5}</style>
<header><b>Label audit</b><span id="cnt"></span>
<select id="f"><option value="unlabelled">Missing labels</option><option value="missed">Model missed</option><option value="all">All</option></select><select id="sp"><option value="any">All splits</option><option>test</option><option>valid</option><option>train</option></select>
<button id="all">Accept all shown</button><button id="auto">Accept all ≥ 0.60</button><button class="p" id="dl">Download decisions</button>
<small>Orange = signature with no label · Blue = label with no detection · Tip: "Accept all shown", then click ✗ on the wrong ones (box on a date, name, title, stamp, or only part of a signature).</small></header>
<main id="m">""" + cards + """</main>
<script>
let dec={};try{dec=JSON.parse(localStorage.getItem('sig-audit')||'{}')}catch(e){}
const save=()=>{try{localStorage.setItem('sig-audit',JSON.stringify(dec))}catch(e){}};const m=document.getElementById('m');
for(const c of m.children)if(dec[c.dataset.id]!==undefined)c.dataset.d=String(dec[c.dataset.id]);
function cnt(){save();const v=Object.values(dec);document.getElementById('cnt').textContent=v.filter(x=>x==1).length+' accepted · '+v.filter(x=>x==0).length+' rejected · '+m.children.length+' total'}
m.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;const c=b.closest('.c');dec[c.dataset.id]=+b.dataset.v;c.dataset.d=b.dataset.v;cnt()});
const flt=()=>{const k=document.getElementById('f').value,sp=document.getElementById('sp').value;for(const c of m.children)c.hidden=!((k=='all'||c.dataset.kind==k)&&(sp=='any'||c.dataset.split==sp))};
document.getElementById('f').onchange=flt;document.getElementById('sp').onchange=flt;
document.getElementById('auto').onclick=()=>{for(const c of m.children)if(c.dataset.kind=='unlabelled'&&+c.dataset.conf>=0.6){dec[c.dataset.id]=1;c.dataset.d='1'}cnt()};
document.getElementById('all').onclick=()=>{for(const c of m.children)if(!c.hidden&&c.dataset.kind=='unlabelled'&&dec[c.dataset.id]===undefined){dec[c.dataset.id]=1;c.dataset.d='1'}cnt()};
document.getElementById('dl').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(dec)],{type:'application/json'}));a.download='decisions.json';a.click()};
document.getElementById('f').dispatchEvent(new Event('change'));cnt();
</script>"""
    open(path, "w", encoding="utf-8").write(page)


if __name__ == "__main__":
    main()
