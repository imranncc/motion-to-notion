"""Require no class loss at any tested setting before considering a change."""
import json
import invariant
import mounting
import stress


def assess(rows):
    expected = {(a, f) for a in mounting.ANGLES for f in stress.FACTORS}
    if len(rows) != len(expected) or {(r["pitch"], r["factor"]) for r in rows} != expected:
        raise ValueError("incomplete comparison")
    gain = False
    loss = False
    for row in rows:
        result = stress.compare({"pair": row["counts"]}, {"pair": row["candidate"]})["pair"]
        if result["by_label"] != row["change"] or [sum(x) for x in row["counts"]] != [20]*4:
            raise ValueError("inconsistent evidence")
        loss |= min(row["change"]) < 0
        gain |= max(row["change"]) > 0
    return "investigate" if gain and not loss else "retain"


def report():
    out = {}
    for name, groups in (("exploration", range(4, 8)), ("replication", range(12, 16))):
        rows = invariant.experiment(groups)
        out[name] = {"rows": rows, "decision": assess(rows)}
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
