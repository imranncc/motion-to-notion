from motion import simulate
from paired import replay


def trace():
    for row in replay(simulate(3, "R")):
        yield f'{row["end"]:3} {row["code"]} {row["higher"]} {int(row["disagree"])}'


if __name__ == "__main__":
    print("end activity higher disagreement")
    print(*trace(), sep="\n")
