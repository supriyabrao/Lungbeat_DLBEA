#!/usr/bin/env python3
"""
collect_hs.py - gather the ARCE-HS family results (HS2, HS3 sweeps, HS4, HS5, HS6, fair eval ...) into one text file.

    python collect_hs.py "C:\\Users\\supri\\Desktop\\obstructive_a"

It looks in every folder under the given root that has a scorecard_test.csv, and prints, per folder:
  - date, script fingerprint, whether a sweep was run, and the key settings (run_settings.json)
  - the test-split scorecard rows (F1 at IoU 0.3 and 0.5, precision/recall, segments per cycle, count error, boundary errors)
  - the paired patient-bootstrap rows for the test split (bootstrap_comparison.csv)
Result: hs_summary.txt (paste its whole content to me).
"""
import csv, datetime, json, sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else sys.exit("give the project folder as the argument")
SKIP = {"site-packages", ".git", "__pycache__", "venv", ".venv"}
OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def rows(p):
    try:
        with open(p, newline="", encoding="utf-8", errors="ignore") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def fmt(v):
    try:
        x = float(v)
        return f"{x:.4g}"
    except (TypeError, ValueError):
        return str(v)


folders = sorted({p.parent for p in root.rglob("scorecard_test.csv") if not any(s in p.parts for s in SKIP)})
if not folders:
    sys.exit("No scorecard_test.csv found under the given folder.")
for d in folders:
    say("\n" + "=" * 90)
    say(f"FOLDER: {d}")
    sc = d / "scorecard_test.csv"
    say(f"scorecard modified: {datetime.datetime.fromtimestamp(sc.stat().st_mtime):%Y-%m-%d %H:%M}")
    rs = d / "run_settings.json"
    if rs.exists():
        try:
            js = json.loads(rs.read_text(encoding="utf-8", errors="ignore"))
            h = js.get("hs3_params", {})
            keep = {k: h[k] for k in ("rescue", "rescue_snr_db", "rescue_min_region_sec", "ext_max_sec", "ext_drop_db",
                                      "ext_end_extra_sec", "do_rhythm", "rhythm_tol", "do_split_merge", "split_ratio",
                                      "do_snap", "snap_win_sec", "pm_scale", "anchor_min", "gap_fill", "period_mode",
                                      "period_scale", "edge_snap_sec", "cand_mode") if k in h}
            say(f"run_settings: swept={js.get('swept')} sha={str(js.get('script_sha256'))[:12]} "
                f"hs_min_fragment={js.get('hs_params', {}).get('min_fragment_sec')} "
                f"min_snr={js.get('rel_params', {}).get('min_snr_db')}")
            say(f"  settings: {keep}")
        except ValueError:
            say("run_settings.json unreadable")
    else:
        say("run_settings.json: none in this folder")
    say("TEST SCORECARD:")
    for r in rows(sc):
        say("  " + " | ".join(f"{k}={fmt(v)}" for k, v in r.items()))
    bc = d / "bootstrap_comparison.csv"
    if bc.exists():
        say("BOOTSTRAP (test split):")
        for r in rows(bc):
            if r.get("split", "test") in ("test", ""):
                say("  " + " | ".join(f"{k}={fmt(v)}" for k, v in r.items()))
    else:
        say("bootstrap_comparison.csv: none in this folder")
Path("hs_summary.txt").write_text("\n".join(OUT), encoding="utf-8")
print("\nSaved hs_summary.txt in", Path("hs_summary.txt").resolve())