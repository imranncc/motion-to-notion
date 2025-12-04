"""Compare batch and receiver output after a known synthetic fault."""
import device
import motion


def compare(label, missing=127):
    trial = motion.simulate(3, label)
    model = device.trained()
    receiver = device.Receiver()
    actual = []
    for tick, xyz in enumerate(trial.samples):
        if tick == missing:
            continue
        result = device.classify(receiver, model, device.Reading(tick, xyz))
        if result is not None:
            actual.append((result.start, result.label))
    expected = []
    for offset, segment in ((0, trial.samples[:missing]),
                            (missing + 1, trial.samples[missing + 1:])):
        if len(segment) >= motion.WIDTH:
            for start, window in motion.windows(segment):
                prediction = model.predict(motion.features(window)[None, :])[0]
                expected.append((offset + start, str(prediction)))
    return actual, expected
