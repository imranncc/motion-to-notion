from pathlib import Path
import json
from compare_effort import report


def page():
    data = json.dumps(report(), allow_nan=False).replace("<", "\\u003c")
    return Path(__file__).with_name("effort.template.html").read_text().replace("__ROWS__", data)


if __name__ == "__main__":
    print(page())
