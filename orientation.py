"""Render the aggregate synthetic mounting comparison as an offline page."""
import json
from pathlib import Path
import decision


def page():
    data = json.dumps(decision.report(), separators=(",", ":")).replace("<", r"\u003c")
    return Path(__file__).with_name("orientation.template.html").read_text().replace("__DATA__", data)


if __name__ == "__main__":
    print(page())
