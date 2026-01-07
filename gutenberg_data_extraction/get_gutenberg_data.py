import requests
import time
from pathlib import Path
import re

BOOK_IDS = [1342, 11, 1661, 84, 2701, 98, 1400, 174, 35]
OUT_DIR = Path("gutenberg/raw")
OUT_DIR.mkdir(parents=True, exist_ok=True)

for book_id in BOOK_IDS:
    url = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
    out = OUT_DIR / f"{book_id}.txt"

    if out.exists():
        continue

    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        out.write_text(r.text, encoding="utf-8")
        print(f"Downloaded {book_id}")
        time.sleep(1)  # be polite
    except Exception as e:
        print(f"Failed {book_id}: {e}")