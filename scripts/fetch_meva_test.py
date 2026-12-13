"""Download the five MEVA test videos (30 minutes each) and their labels: about 6 GB.

    python scripts/fetch_meva_test.py

How they were chosen: docs/evaluation_protocol.md.
"""
import json
from pathlib import Path

import fetch_meva_demo

OUT = Path(__file__).resolve().parents[1] / "data" / "datasets" / "meva_test"
VIDEOS = (("school.G638", "2018-03-15", "14:50"), ("school.G330", "2018-03-13", "16:05"),
          ("hospital.G436", "2018-03-13", "15:50:02"), ("school.G336", "2018-03-13", "15:55:03"),
          ("bus.G508", "2018-03-15", "15:30"))

if __name__ == "__main__":
    for camera, date, start in VIDEOS:
        fetch_meva_demo.main(["--camera", camera, "--date", date, "--start", start, "--out", str(OUT)])
        events = json.loads((OUT / f"gt_{camera}.json").read_text(encoding="utf-8"))["events"]
        print(camera, len(events), "labelled object activities", flush=True)
