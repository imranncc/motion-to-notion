"""Desktop device simulator. No sensors, files or network required."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real
import motion as m


@dataclass(frozen=True)
class Reading:
    tick: int
    xyz: tuple

    def __post_init__(self):
        if type(self.tick) is not int or self.tick < 0:
            raise ValueError("invalid tick")
        if len(self.xyz)!=3 or any(isinstance(v,bool) or not isinstance(v,Real)
                                   or not isfinite(v) for v in self.xyz):
            raise ValueError("invalid acceleration")
        object.__setattr__(self,"xyz",tuple(map(float,self.xyz)))


PERIOD = 1000//m.HZ


def tick_for(ms):
    if type(ms) is not int or ms < 0:
        raise ValueError("invalid timestamp")
    tick = (ms+PERIOD//2)//PERIOD
    if abs(ms-tick*PERIOD)>4:
        raise ValueError("timing jitter")
    return tick


def continuity(previous,current):
    if previous is None:
        return "start"
    delta=current.tick-previous.tick
    if delta==0:
        return "duplicate" if current==previous else "conflict"
    if delta<0:
        return "reverse"
    return "next" if delta==1 else "gap"
