"""Passive queue diagnostics on historical snapshots. Zero order, wallet or signing interfaces."""
from bisect import bisect_right
import json
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def records(lines, start):
    """Keep tape order and one leg per window. Never move a late event back in time."""
    leg, market, clock, late = None,None,start,0
    quotes,prints=[],[]
    for line in lines:
        event=json.loads(line)
        if "timestamp" not in event:
            continue
        stamp=int(event["timestamp"])
        if stamp<start or stamp>=start+300000:
            continue
        if market is None:
            market=event["market"]
        if event["market"]!=market:
            raise ValueError("Mixed market")
        late += int(stamp<clock)
        clock=max(stamp,clock)
        if leg is None and event["event_type"]=="book":
            leg=event["asset_id"]
        if leg is None or leg!=event.get("asset_id"):
            continue
        if event["event_type"]=="book":
            bids=[(float(v["price"]),float(v["size"])) for v in event["bids"]]
            asks=[(float(v["price"]),float(v["size"])) for v in event["asks"]]
            b,q=max(bids,default=(0.,0.))
            a,z=min(asks,default=(1.,0.))
            good=(0<b<a<1 and 0<q<math.inf and 0<z<math.inf)
            quotes.append((clock,b,a,q,z,good))
        elif event["event_type"]=="last_trade_price" and event.get("side")=="SELL":
            price,amount=float(event["price"]),float(event["size"])
            if 0<price<1 and 0<amount<math.inf:
                prints.append((clock,stamp,price,amount))
    return quotes,prints,late


def probe(quotes,prints,start,delay=250, *, queue_factor=1., horizon_ms=1000):
    """Classify observable equal-price sell volume. Do not equate this with a real fill."""
    if type(delay) is not int or not 0<=delay<=1000:
        raise ValueError("Delay must be 0 to 1000 ms")
    if not math.isfinite(queue_factor) or not 0 <= queue_factor <= 5 or type(horizon_ms) is not int or not 1 <= horizon_ms <= 2000:
        raise ValueError("Check queue factor or mark horizon")
    times=[q[0] for q in quotes]
    trades=[r[0] for r in prints]
    if times!=sorted(times) or trades!=sorted(trades):
        raise ValueError("Expected arrival order")
    def at(t):
        j=bisect_right(times,t)-1
        if j>=0 and t-times[j]<=600 and quotes[j][5]:
            return quotes[j]
    counts=dict(grids=0,no_signal=0,arrival_missing=0,moved=0,censored=0,at_risk=0,touched=0,
                partial=0,depleted=0,missing_mark=0)
    rows=[]
    for t in range(start+30000,start+285000,5000):
        counts["grids"]+=1
        q=at(t)
        if q is None:
            counts["no_signal"]+=1
            continue
        arrival=t+delay
        entry=at(arrival)
        if entry is None:
            counts["arrival_missing"]+=1
            continue
        if entry[1]!=q[1]:
            counts["moved"]+=1
            continue
        end=arrival+2000
        # Apply the same coverage rule whether or not a proxy event occurred.
        observed=quotes[bisect_right(times,arrival):bisect_right(times,end)]
        stamps=[entry[0]]+[v[0] for v in observed]+[end]
        if (at(end) is None or not all(v[5] for v in observed)
                or max(v-u for u,v in zip(stamps,stamps[1:]))>600):
            counts["censored"]+=1
            continue
        counts["at_risk"]+=1
        ahead=entry[3]*queue_factor
        total,fill=0.,None
        for ts,original,price,amount in prints[bisect_right(trades,arrival):bisect_right(trades,end)]:
            if original>arrival and price==q[1]:
                total+=amount
                if total>=ahead+1:
                    fill=ts
                    break
        counts["touched"]+=int(total>=1)
        counts["partial"]+=int(ahead<total<ahead+1)
        counts["depleted"]+=int(fill is not None)
        mark=None
        if fill is not None:
            later=at(fill+horizon_ms)
            if later:
                mark=(later[1]+later[2])/2-q[1]
            else:
                counts["missing_mark"]+=1
        # Predictors end at decision. Queue at arrival and subsequent trades only define the proxy.
        _,bid,ask,qb,qa,_=q
        features=[bid,ask-bid,math.log1p(qb),math.log1p(qa),(qb-qa)/(qb+qa),(t-start)/300000]
        rows.append((features,int(fill is not None),mark))
    return counts,rows


def compare(train,held):
    if not train or not held:
        raise ValueError("Empty split")
    x,y,_=zip(*train)
    z,t,m=zip(*held)
    prior=(sum(y)+1)/(len(y)+2)
    if len(set(y))!=2:
        raise ValueError("No class variation in earlier windows")
    model=make_pipeline(StandardScaler(), LogisticRegression(C=.25,max_iter=500)).fit(x,y)
    p=model.predict_proba(z)[:,1]
    measured=[v for v in m if v is not None]
    def metrics(v):
        return dict(brier=float(brier_score_loss(t,v)),log_loss=float(log_loss(t,v,labels=[0,1])),
                    forecast=float(np.mean(v)))
    return dict(train=len(train),held=len(t),earlier_events=int(sum(y)),events=int(sum(t)),
                prior=metrics(np.full(len(t),prior)),model=metrics(p),
                observed=float(np.mean(t)),markouts=len(measured),
                mean_markout=float(np.mean(measured)) if measured else None,
                negative_markouts=sum(v<0 for v in measured))
