"""Drop one sensor tick immediately before the first complete window."""
from device import Prediction, Reading, Receiver, smooth


def replay():
    receiver = Receiver()
    ready = []
    for tick in range(320):
        if tick == 127:
            continue
        sample = Reading(tick, (0, 0, 1))
        if receiver.accept(sample) is not None:
            ready.append(tick)
    labels = smooth(Prediction(tick, label) for tick, label in
                    [(127, "S"), (191, "R"), (319, "W"), (383, "H")])
    return receiver.dropped, ready, "".join(p.label for p in labels)


if __name__ == "__main__":
    dropped, ready, shown = replay()
    print(f"Missing ticks: {dropped}")
    print(f"Window ends: {ready}")
    print(f"Separate vote probe: {shown}")
