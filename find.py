# find_it.py - finds scripts and result files that mention the Lung Beat evaluation
from pathlib import Path

ROOT = Path(r"C:\Users\supri\Desktop\obstructive_a")   # change if your work is elsewhere
KEYWORDS = ["coverage", "null", "6099", "0.96", "onset", "lungbeat", "LungBeat", "breath"]

print("Python files that mention several keywords:\n")
hits = []
for f in ROOT.rglob("*.py"):
    try:
        text = f.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        continue
    found = [k for k in KEYWORDS if k in text]
    if len(found) >= 3:
        hits.append((len(found), f, found))
for n, f, found in sorted(hits, key=lambda x: -x[0])[:25]:
    print(f"{n} keywords | {f} | {found}")

print("\nRecent result files (csv/json/txt) mentioning coverage or null:\n")
for f in ROOT.rglob("*"):
    if f.suffix.lower() in (".csv", ".json", ".txt") and f.stat().st_size < 5_000_000:
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")[:200000]
        except Exception:
            continue
        if "coverage" in text.lower() and "null" in text.lower():
            print(f)