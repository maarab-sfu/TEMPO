"""Does the video memory keep people apart, and keep each person together?

    python scripts/eval_identity.py outputs/video_memory/<memory folder>

Compares the identities of a finished memory with hand labels. Every person counts the same, so
somebody who walks through in ten seconds matters as much as somebody who sits there all day.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.object_history.geometry import box_iou  # noqa: E402

LABELS = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "identity_meva.json"
LEAST = 3  # sightings before a mix-up or a fragment counts


def evaluate(people, labels):
    """``people``: memory["people"]; ``labels``: {name: pieces of [t, x1, y1, x2, y2]}."""
    seen = defaultdict(list)
    for piece in people:
        for row in piece["track"]:
            seen[round(row[0], 1)].append((row[1:5], piece["identity"]))
    table, total = defaultdict(Counter), Counter()
    for name, pieces in labels.items():
        for t, *box in (row for piece in pieces for row in piece):
            total[name] += 1
            overlap, identity = max(((box_iou(box, other), i) for other, i in seen[round(t, 1)]), default=(0, None))
            if overlap >= 0.6:
                table[identity][name] += 1
    mixed = {i: dict(c) for i, c in table.items() if sum(n >= LEAST for n in c.values()) > 1}
    affected = {name for c in mixed.values() for name, n in c.items() if n >= LEAST}
    parts = {name: [c[name] for c in table.values() if c[name]] for name in total}
    return {
        "people": len(total),
        "people_mixed_with_somebody": len(affected),
        "identities_with_two_people": mixed,
        "share_under_main_identity": round(sum(max(parts[n], default=0) / total[n] for n in total) / len(total), 3),
        "identities_per_person": round(sum(sum(v >= LEAST for v in parts[n]) for n in total) / len(total), 2),
        "sightings_tracked": round(sum(map(sum, parts.values())) / sum(total.values()), 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("memory", type=Path)
    parser.add_argument("--labels", type=Path, default=LABELS)
    args = parser.parse_args()
    memory = json.loads((args.memory / "memory.json").read_text(encoding="utf-8"))
    labels = json.loads(args.labels.read_text(encoding="utf-8"))["people"]
    print(json.dumps(evaluate(memory["people"], labels), indent=2))
