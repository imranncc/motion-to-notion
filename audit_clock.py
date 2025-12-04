"""Test the simulated receiver with elapsed times, repeats and losses."""
import device
import motion


def run(events):
    receiver = device.Receiver()
    ends = []
    bad_time = 0
    for ms, xyz in events:
        try:
            tick = device.tick_for(ms)
        except ValueError:
            receiver.clear()
            bad_time += 1
            continue
        sample = device.Reading(tick, xyz)
        if receiver.accept(sample) is not None:
            ends.append(tick)
    return dict(ends=ends, dropped=receiver.dropped,
                repeats=receiver.repeats, rejected_times=bad_time)


def events():
    for i, xyz in enumerate(motion.simulate(4, "W").samples):
        yield i * device.PERIOD + (4 if i % 2 == 0 else -4), xyz
