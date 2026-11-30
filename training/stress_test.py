r"""Quick load test of the live API: N users at once, each sends verify jobs and waits for the result.

    python -m training.stress_test --url https://13-211-105-166.sslip.io ^
        --doc C:\...\1_document_two_signatures.png --ref C:\...\2_reference_signature.png --users 1 5 10 --per-user 3

Prints, per level: jobs, errors, throughput (jobs/min), p50 / p95 / max seconds (submit -> result).
Cold start: restart the worker first (docker compose restart worker) and look at the first job of the 1-user run.
Saves stress_results.csv.
"""
import argparse
import csv
import statistics
import threading
import time

import requests


def one_job(url, doc, ref):
    t0 = time.time()
    with open(doc, "rb") as d, open(ref, "rb") as r:
        res = requests.post(f"{url}/v1/verify", files={"document": d, "reference": r}, timeout=60)
    res.raise_for_status()
    job = res.json()["job_id"]
    while True:
        j = requests.get(f"{url}/v1/jobs/{job}", timeout=30).json()
        if j.get("status") in ("done", "failed"):
            return time.time() - t0, j["status"] == "done"
        if time.time() - t0 > 300:
            return time.time() - t0, False
        time.sleep(0.5)


def level(url, doc, ref, users, per_user):
    out, lock, errors = [], threading.Lock(), []

    def user():
        for _ in range(per_user):
            try:
                s, ok = one_job(url, doc, ref)
            except Exception as e:
                print("  job failed:", repr(e)[:200])
                s, ok = float("nan"), False
            with lock:
                out.append((s, ok))

    t0 = time.time()
    ts = [threading.Thread(target=user) for _ in range(users)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    wall = max(time.time() - t0, 1e-6)
    lat = sorted(s for s, ok in out if ok)
    p = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else float("nan")
    return {"users": users, "jobs": len(out), "errors": sum(not ok for _, ok in out),
            "throughput_per_min": round(len(lat) / wall * 60, 1), "p50_s": round(p(0.5), 2),
            "p95_s": round(p(0.95), 2), "max_s": round(lat[-1], 2) if lat else None,
            "first_job_s": round(out[0][0], 2) if out else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--doc", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--users", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--per-user", type=int, default=3)
    a = ap.parse_args()
    import os
    for f in (a.doc, a.ref):
        if not os.path.exists(f):
            raise SystemExit(f"File not found: {f}")
    rows = []
    for u in a.users:
        r = level(a.url.rstrip("/"), a.doc, a.ref, u, a.per_user)
        rows.append(r)
        print(r)
    with open("stress_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("\nusers | jobs | errors | jobs/min | p50 s | p95 s | max s")
    for r in rows:
        print(f"{r['users']:5} | {r['jobs']:4} | {r['errors']:6} | {r['throughput_per_min']:8} | "
              f"{r['p50_s']:5} | {r['p95_s']:5} | {r['max_s']}")
    print("Saved stress_results.csv")


if __name__ == "__main__":
    main()
