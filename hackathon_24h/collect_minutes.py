"""A06: snapshot public minute bars for the existing universe. No broker or tokens."""
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import time
import threading
import urllib.request
from urllib.error import HTTPError

from ownership import check, owned, ROOT
from collect import read, U, KST, digest

DATA = ROOT/"data"/"minutes_A06"
MANIFEST = DATA/"manifest.json"
slow = threading.Event()


def fetch(pair):
    symbol, interval = pair
    url = "https://query1.finance.yahoo.com/v8/finance/chart/"+symbol+"?range=60d&interval="+interval
    file = owned(DATA/(symbol+"_"+interval+".json"))
    meta = owned(file.with_suffix(".source"))
    if file.exists() and meta.exists():
        row = json.loads(meta.read_text())
        if row["hash"] != digest(file):
            raise ValueError(symbol)
        return row
    if file.exists() or meta.exists():
        raise ValueError("Incomplete archive "+file.name)
    for attempt in range(3):
        if slow.is_set():
            return None
        time.sleep(.38+attempt*2)
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"}),timeout=18) as r:
                raw = r.read()
            obj = json.loads(raw)["chart"]["result"][0]
            info = obj["meta"]
            if (info["symbol"]!=symbol or info["currency"]!="KRW" or
                info["dataGranularity"]!=interval or not obj["timestamp"]):
                raise ValueError("Metadata mismatch")
            row = dict(symbol=symbol,interval=interval,file=file.name,url=url,
                       received=dt.datetime.now(KST).isoformat(),hash=hashlib.sha256(raw).hexdigest(),
                       count=len(obj["timestamp"]),start=obj["timestamp"][0],last=obj["timestamp"][-1])
            with file.open("xb") as f:
                f.write(raw)
            with meta.open("x",encoding="utf8") as f:
                json.dump(row,f)
            return row
        except HTTPError as e:
            message = str(e)
            if e.code==429:
                slow.set()
                return None
            if e.code in (400,404,422):
                break
        except (ValueError,KeyError,TypeError,IndexError,TimeoutError,urllib.error.URLError) as e:
            message = str(e)
    return dict(symbol=symbol,interval=interval,url=url,error=message)


def main():
    check()
    owned(DATA).mkdir(exist_ok=True)
    if MANIFEST.exists():
        raise FileExistsError("Snapshot already sealed")
    pairs = [(r["symbol"],period) for r in read(U) if r["status"]=="ok" for period in ("5m","15m")]
    records = []
    with cf.ThreadPoolExecutor(3) as pool:
        for row in pool.map(fetch,pairs):
            if row:
                records.append(row)
            if row and len(records)%60==0:
                print(len(records),"/",len(pairs),flush=True)
    if slow.is_set():
        raise RuntimeError("Source rate limit. Archive can resume later.")
    failures = [r for r in records if "error" in r]
    print("Completed",len(records),"errors",len(failures),failures[:2])
    if len(failures)>len(pairs)//5:
        raise RuntimeError("Insufficient coverage")
    with owned(MANIFEST).open("x",encoding="utf8") as f:
        json.dump(dict(universe=digest(U),files=records),f,indent=2)
    print("Sealed",digest(MANIFEST))


if __name__=="__main__":
    main()
