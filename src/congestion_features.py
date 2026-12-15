"""Congestion forecasting: predict the NEXT signal cycle's congestion index and delay per camera.

Targets are rebuilt from the data (the CSV's own `predicteddelay`/`predictedqueue` columns equal the
PREVIOUS cycle's value -> they point backwards and are NOT used):
    next_congestionindex = congestionindex shifted -1 within camera
    next_delay           = avgdelaypercycle shifted -1 within camera
    next_queue           = meanqueuepercycle shifted -1 within camera
Only pairs of consecutive observations <= MAX_GAP_MIN apart are kept (no jumping across the overnight gap).
All current-cycle columns are legitimate inputs. Weather etc. are constant in this extract -> excluded.
"""
import pandas as pd

TARGETS = ["next_congestionindex", "next_delay", "next_queue"]
UNUSED = ["predicteddelay", "predictedqueue"]       # backwards-pointing columns, never inputs
TIME_COL, GROUP_COL, MAX_GAP_MIN = "dateobserved", "cameraid", 20

NUM = [
    "activecycletime", "averagegapdistance", "averageheadwaytime", "averagequeuelength",
    "averagevehiclespeed", "avgdelaypercycle", "congestionindex", "intensity", "meanoccupancy",
    "meanqueuepercycle", "occupancy", "vehiclecount", "speedlimit", "totallanenumber", "greentime",
    "redtime", "signalphaseid", "hour", "dayofweek", "minute_of_day",
]
CAT = ["roadclass", "junctionid", "currentphaseid"]
FEATURES = NUM + CAT
SENSORS = ["averagevehiclespeed", "occupancy", "vehiclecount", "avgdelaypercycle"]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates (a camera reported under 2 road segments), and repeated stale readings."""
    d = raw.drop_duplicates(subset=[c for c in raw.columns if c != "roadsegmentid"])
    d = d.assign(_ts=pd.to_datetime(d[TIME_COL], utc=True)).sort_values([GROUP_COL, "_ts"])
    stale = (d[SENSORS] == d.groupby(GROUP_COL)[SENSORS].shift(1)).all(axis=1)
    return d[~stale].drop(columns="_ts")


def add_time(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    ts = pd.to_datetime(d[TIME_COL], utc=True)
    d["hour"], d["dayofweek"] = ts.dt.hour, ts.dt.day_of_week
    d["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
    return d


def build_training_frame(raw: pd.DataFrame) -> pd.DataFrame:
    d = add_time(clean(raw))
    d = d.assign(_ts=pd.to_datetime(d[TIME_COL], utc=True)).sort_values([GROUP_COL, "_ts"])
    g = d.groupby(GROUP_COL)
    d["next_congestionindex"] = g["congestionindex"].shift(-1)
    d["next_delay"] = g["avgdelaypercycle"].shift(-1)
    d["next_queue"] = g["meanqueuepercycle"].shift(-1)
    gap = (g["_ts"].shift(-1) - d["_ts"]).dt.total_seconds() / 60
    d = d[(gap <= MAX_GAP_MIN) & d["next_delay"].notna() & d["next_queue"].notna()]
    return d.sort_values("_ts").drop(columns="_ts").reset_index(drop=True)
