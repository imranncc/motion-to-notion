"""Compare each synthetic condition to the upright sensor at equal amplitude."""
import json
import numpy as np
import mounting
import stress


def compare(rows):
    indexed = {(row["pitch"], row["factor"]): row for row in rows}
    required = {(a, f) for a in mounting.ANGLES for f in stress.FACTORS}
    if len(rows) != len(indexed) or set(indexed) != required:
        raise ValueError("missing or repeated condition")
    out = []
    for angle, factor in sorted(required):
        row = indexed[angle, factor]
        counts = np.asarray(row["counts"])
        if row["groups"] != [4, 5, 6, 7] or counts.shape != (4, 4) or not np.all(counts.sum(1) == 20):
            raise ValueError("unexpected evaluation support")
        reference = indexed[0, factor]["counts"]
        delta = stress.compare({"same": reference}, {"same": counts})["same"]
        out.append({**row, "correct": delta["candidate"], "by_class": delta["by_label"],
                    "delta": delta["delta"]})
    return out


if __name__ == "__main__":
    print(json.dumps(compare(mounting.sweep()), indent=2))
