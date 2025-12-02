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


class Receiver:
    def __init__(self):
        self.stream=m.Stream()
        self.last=None
        self.dropped=0
        self.repeats=0
        self.rejected=0

    def clear(self):
        self.stream.reset()
        self.last=None

    def accept(self,r):
        kind=continuity(self.last,r)
        if kind=="duplicate":
            self.repeats+=1
            return None
        if kind in ("reverse","conflict"):
            self.rejected+=1
            self.clear()
            raise ValueError(kind)
        if kind=="gap":
            self.dropped+=r.tick-self.last.tick-1
            self.clear()
        self.last=r
        return self.stream.push(r.tick,r.xyz)


@dataclass(frozen=True)
class Prediction:
    end: int
    label: str

    def __post_init__(self):
        if type(self.end) is not int or self.end<m.WIDTH-1 or self.label not in m.LABELS:
            raise ValueError("invalid prediction")

    @property
    def start(self):
        return self.end-m.WIDTH+1

    @property
    def ready_ms(self):
        return self.end*PERIOD


def classify(receiver,model,r):
    vector=receiver.accept(r)
    if vector is not None:
        label=str(model.predict(vector[None,:])[0])
        return Prediction(r.tick,label)


def trained():
    train,_=m.split(m.dataset())
    return m.fit(train)


class Button:
    def __init__(self):
        self.down=None
        self.last=-1

    def event(self,kind,ms):
        if kind not in ("pressed","held","released") or type(ms) is not int or ms<0 or ms<self.last:
            raise ValueError("control event")
        self.last=ms
        if kind=="pressed":
            if self.down is None:
                self.down=ms
        elif self.down is not None:
            if ms-self.down>=2000:
                self.down=None
                return "stop"
            if kind=="released":
                self.down=None
                return "toggle"


LIGHTS={"S":("Sitting","#0000ff"),"W":("Walking","#00ff00"),
        "R":("Running","#ff0000"),"H":("Hopping","#ffff00"),
        "idle":("Paused","#323232"),"warm":("Collecting","#323232"),
        "stop":("Stopped","#000000")}


def light(state):
    if state not in LIGHTS:
        raise ValueError("unknown display")
    return LIGHTS[state]


class Controller:
    def __init__(self,model):
        self.model=model
        self.button=Button()
        self.receiver=Receiver()
        self.mode="idle"
        self.display="idle"

    def control(self,kind,ms):
        if self.mode=="stop":
            return
        event=self.button.event(kind,ms)
        if event is None:
            return
        self.receiver.clear()
        if event=="stop":
            self.mode=self.display="stop"
        elif self.mode=="idle":
            self.mode,self.display="active","warm"
        else:
            self.mode=self.display="idle"


    def sample(self,tick,xyz):
        if self.mode!="active":
            return None
        try:
            reading=Reading(tick,xyz)
            if continuity(self.receiver.last,reading)=="gap":
                self.display="warm"
            result=classify(self.receiver,self.model,reading)
        except (ValueError,TypeError,FloatingPointError):
            self.receiver.clear()
            self.display="warm"
            raise
        if result is not None:
            self.display=result.label
        return result


class Trace:
    def __init__(self):
        self.events=[]
        self.last=-1

    def observe(self,ms,state):
        light(state)
        if type(ms) is not int or ms<0 or ms<self.last:
            raise ValueError("event time")
        self.last=ms
        if not self.events or self.events[-1][1]!=state:
            self.events.append((ms,state))


def routine(model):
    c=Controller(model)
    trace=Trace()
    trace.observe(0,c.display)
    for base,label in [(100,"S"),(4100,"W")]:
        c.control("pressed",base-50)
        c.control("released",base)
        trace.observe(base,c.display)
        for i,v in enumerate(m.simulate(3,label,160).samples):
            c.sample(base//PERIOD+i,v)
            trace.observe(base+i*PERIOD,c.display)
        c.control("pressed",base+3210)
        c.control("released",base+3250)
        trace.observe(base+3250,c.display)
    c.control("pressed",7500)
    c.control("held",9500)
    trace.observe(9500,c.display)
    return trace.events


def switches(group=3):
    for a in m.LABELS:
        for b in m.LABELS:
            if a!=b:
                yield a,b,m.simulate(group,a).samples,m.simulate(group,b).samples


def transition(model,x,y):
    receiver=Receiver()
    results=[]
    for tick,v in enumerate(list(x)+list(y)):
        p=classify(receiver,model,Reading(tick,v))
        if p is not None:
            results.append(p)
    return results


def smooth(results):
    shown=previous=None
    output=[]
    for p in results:
        if shown is None or previous==p.label:
            shown=p.label
        previous=p.label
        output.append(Prediction(p.end,shown))
    return output


def metrics(results,start,source,target):
    last=source
    changes=0
    delay=None
    for p in results:
        if p.end<start:
            continue
        if p.label!=last:
            changes+=1
        last=p.label
        if p.label==target and delay is None:
            delay=(p.end-start)*PERIOD
    return {"delay_ms":delay,"extra":max(0,changes-int(delay is not None))}


def choose(rows):
    saved=0
    for row in rows:
        raw,filtered=row["raw"],row["filtered"]
        a,b=raw["delay_ms"],filtered["delay_ms"]
        if a is not None and (b is None or b-a>m.STRIDE*PERIOD):
            return "raw"
        saved+=raw["extra"]-filtered["extra"]
    return "filtered" if saved>0 else "raw"


def experiment(model,group=3):
    rows=[]
    for a,b,x,y in switches(group):
        result=transition(model,x,y)
        rows.append(dict(pair=a+" to "+b,raw=metrics(result,len(x),a,b),
                         filtered=metrics(smooth(result),len(x),a,b)))
    return {"rows":rows,"choice":choose(rows)}


def summarize(rows):
    report={"pairs":len(rows),"choice":choose(rows)}
    for kind in ("raw","filtered"):
        delays=[v[kind]["delay_ms"] for v in rows if v[kind]["delay_ms"] is not None]
        report[kind]=dict(misses=len(rows)-len(delays),
                          extra=sum(v[kind]["extra"] for v in rows),
                          worst_ms=max(delays,default=None))
    return report


def fresh(model):
    rows=[r for g in range(8,12) for r in experiment(model,g)["rows"]]
    return summarize(rows)


def timeline(model,source,target,group=3):
    if source==target:
        raise ValueError("choose distinct labels")
    x,y=[m.simulate(group,k).samples for k in (source,target)]
    items=transition(model,x,y)
    return [dict(start=p.start,end=p.end,ms=p.ready_ms,raw=p.label,filtered=q.label,
                 expected=target if p.end>=len(x) else source,
                 mixed=p.start<len(x)<=p.end) for p,q in zip(items,smooth(items))]


def playback(model):
    return {"lights":LIGHTS,"switches":{a+" → "+b:timeline(model,a,b)
            for a,b,_,_ in switches()},"controls":routine(model)}
