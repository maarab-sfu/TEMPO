"""Download the five MEVA test videos (30 minutes each) and their labels: about 6 GB.

    python scripts/fetch_meva_test.py
    python scripts/fetch_meva_test.py --actions     # the six videos of test 3, short actions

How they were chosen: docs/evaluation_protocol.md.
"""
import json
import shutil
import sys
from pathlib import Path

import fetch_meva_demo

OUT = Path(__file__).resolve().parents[1] / "data" / "datasets" / "meva_test"
VIDEOS = (("school.G638", "2018-03-15", "14:50"), ("school.G330", "2018-03-13", "16:05"),
          ("hospital.G436", "2018-03-13", "15:50:02"), ("school.G336", "2018-03-13", "15:55:03"),
          ("bus.G508", "2018-03-15", "15:30"))
ACTION_VIDEOS = (("bus.G506", "2018-03-15", "14:50:01"), ("hospital.G341", "2018-03-15", "14:50:06"),
                 ("school.G424", "2018-03-13", "17:05:03"), ("school.G328", "2018-03-13", "17:05"),
                 ("bus.G505", "2018-03-15", "15:30"), ("school.G339", "2018-03-15", "14:50"))

if __name__ == "__main__":
    if "--actions" in sys.argv:
        OUT, VIDEOS = OUT.with_name("meva_action_test"), ACTION_VIDEOS
    for camera, date, start in VIDEOS:
        fetch_meva_demo.main(["--camera", camera, "--date", date, "--start", start, "--out", str(OUT)])
        events = json.loads((OUT / f"gt_{camera}.json").read_text(encoding="utf-8"))["events"]
        print(camera, len(events), "labelled object activities", flush=True)
        shutil.rmtree(OUT / "clips")  # joined by now, and large
