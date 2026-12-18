"""Collect public benchmark history only. Preserve each A07 source independently."""
from ownership import ROOT, owned, check
from collect import digest, KST
import json
import time
import urllib.request
import urllib.parse
import datetime as dt

FOLDER = ROOT/"data"/"context_A07"
MANIFEST = FOLDER/"manifest.json"
INDEXES = {"k200":"069500.KS","k150":"229200.KS","sp500":"^GSPC","chips":"SOXX","vix":"^VIX"}


def collect():
    check()
    owned(FOLDER).mkdir(exist_ok=True)
    if MANIFEST.exists():
        raise FileExistsError("Snapshot is sealed")
    rows = {}
    for key, ticker in INDEXES.items():
        for period in (["1d","1h"] if ticker.endswith(".KS") else ["1d"]):
            tag = key+"_"+period
            out = owned(FOLDER/(tag+".json"))
            source = owned(FOLDER/(tag+".source"))
            if not out.exists():
                url = ("https://query1.finance.yahoo.com/v8/finance/chart/"+
                       urllib.parse.quote(ticker,safe="")+"?range="+("5y" if period=="1d" else "2y")+
                       "&interval="+period)
                time.sleep(.55)
                with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"}),timeout=20) as res:
                    raw = res.read()
                s = json.loads(raw)["chart"]["result"][0]
                meta = s["meta"]
                if meta["symbol"]!=ticker or meta["dataGranularity"]!=period:
                    raise ValueError("Unexpected source")
                with out.open("xb") as f:
                    f.write(raw)
                record = dict(ticker=ticker,source=url,received=dt.datetime.now(KST).isoformat(),
                    rows=len(s["timestamp"]),hash=digest(out),name=meta.get("longName",meta.get("shortName")),
                    zone=meta["exchangeTimezoneName"])
                with source.open("x",encoding="utf8") as f:
                    json.dump(record,f)
            row=json.loads(source.read_bytes())
            if row["hash"]!=digest(out):
                raise ValueError(tag)
            rows[tag]=row
            print(tag,row["name"],row["rows"],row["zone"],flush=True)
    with owned(MANIFEST).open("x",encoding="utf8") as f:
        json.dump(rows,f,indent=2)
    print(digest(MANIFEST))


if __name__=="__main__":
    collect()
