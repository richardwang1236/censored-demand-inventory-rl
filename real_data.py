"""Real-data pipeline, part 1: UCI Online Retail II -> daily demand traces of seasonal, intermittent SKUs.

Data: Chen (2019), "Online Retail II", UCI Machine Learning Repository, doi:10.24432/C5CG6D. All transactions of a
UK-based online gift wholesaler, 1 Dec 2009 - 9 Dec 2011 (two sheets: "Year 2009-2010", "Year 2010-2011").

Cleaning: drop cancellations (invoice starting with 'C'), non-positive quantities or prices, and non-product
stock codes (postage, fees, manual adjustments, ...); also drop an order line when the same customer cancelled the
same quantity of the same item later (that order never shipped). Demand of an item on a day = total quantity
ordered that day. Each item's demand is expressed in its own 'pack' unit = the median quantity per order line in the
calibration year, so that all items share one cost scale (a positive day stays >= 1 pack).

SKU selection (fixed in advance, computed only from the calibration year 2010, never from the 2011 test year):
  * sold in Dec 2009/Jan 2010 and still sold in Nov 2011 (active over the whole horizon)
  * intermittent off-season: positive demand on 3-40% of the days Jan-Aug 2010
  * seasonal: mean daily demand Sep-Nov 2010 at least 2.5x the Jan-Aug 2010 mean
  * at least 20 days with positive demand in 2010
  * 99th percentile of positive daily demand in 2010 <= 40 packs (demand above it = special orders, capped)
Output: real/series.npz with D2010 (n x 365), D2011 (n x 343: Jan 1 - Dec 9), item codes, descriptions, packs.
"""
import argparse, io, json, os, re, zipfile
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="online_retail_II.xlsx / .csv, or the UCI .zip")
ap.add_argument("--out", default="real")
ap.add_argument("--max_sku", type=int, default=200)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)


def read_any(path):
    if path.lower().endswith(".zip"):
        z = zipfile.ZipFile(path)
        inner = [n for n in z.namelist() if n.lower().endswith((".xlsx", ".csv")) and not n.startswith("__MACOSX")]
        assert inner, f"no xlsx/csv inside {path}: {z.namelist()}"
        data = z.read(inner[0])
        return read_bytes(inner[0], data)
    return read_bytes(path, open(path, "rb").read())


def read_bytes(name, data):
    if name.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(data), encoding="latin-1", dtype={"Invoice": str, "StockCode": str, "InvoiceNo": str})
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype={"Invoice": str, "StockCode": str, "InvoiceNo": str})
    return pd.concat(sheets.values(), ignore_index=True)


df = read_any(args.src)
df = df.rename(columns={"InvoiceNo": "Invoice", "UnitPrice": "Price", "CustomerID": "Customer ID"})
n0 = len(df)
df = df.drop_duplicates()
df["Invoice"] = df["Invoice"].astype(str); df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["day"] = df["InvoiceDate"].dt.normalize()
cancel = df[df["Invoice"].str.startswith("C") | (df["Quantity"] < 0)].copy()
df = df[~df["Invoice"].str.startswith("C") & (df["Quantity"] > 0) & (df["Price"] > 0)]
df = df[df["StockCode"].str.match(r"^\d{5}[A-Z]{0,2}$")]
# drop order lines that the same customer cancelled (same item, same quantity, cancellation on/after the order date)
cancel = cancel[cancel["Customer ID"].notna()]
cancel["q"] = -cancel["Quantity"]
key = ["Customer ID", "StockCode"]
m = df[df["Customer ID"].notna()].reset_index().merge(cancel[key + ["q", "InvoiceDate"]].rename(columns={"InvoiceDate": "cdate"}),
                                                      left_on=key + ["Quantity"], right_on=key + ["q"])
m = m[m["cdate"] >= m["InvoiceDate"]]
drop_idx = m.drop_duplicates(subset=key + ["q", "cdate"])["index"].unique()   # one order line per cancellation
df = df.drop(index=drop_idx)
print(f"rows {n0} -> {len(df)} after cleaning ({len(drop_idx)} cancelled order lines removed)")

days = pd.date_range("2009-12-01", "2011-12-09", freq="D")
d2010 = pd.date_range("2010-01-01", "2010-12-31", freq="D"); d2011 = pd.date_range("2011-01-01", "2011-12-09", freq="D")
daily = df.groupby(["StockCode", "day"])["Quantity"].sum().unstack(fill_value=0).reindex(columns=days, fill_value=0)
desc = df.groupby("StockCode")["Description"].agg(lambda s: s.dropna().astype(str).mode().iloc[0] if s.notna().any() else "")
pack = df[(df["day"] >= d2010[0]) & (df["day"] <= d2010[-1])].groupby("StockCode")["Quantity"].median()

off = (daily.columns >= "2010-01-01") & (daily.columns < "2010-09-01")
ins = (daily.columns >= "2010-09-01") & (daily.columns < "2010-12-01")
y10 = (daily.columns >= "2010-01-01") & (daily.columns <= "2010-12-31")
early = (daily.columns < "2010-02-01"); late = (daily.columns >= "2011-11-01") & (daily.columns < "2011-12-01")
st = pd.DataFrame(dict(
    active=(daily.loc[:, early].sum(1) > 0) & (daily.loc[:, late].sum(1) > 0),
    q_off=(daily.loc[:, off] > 0).mean(1),
    ratio=daily.loc[:, ins].mean(1) / np.maximum(daily.loc[:, off].mean(1), 1e-9),
    npos=(daily.loc[:, y10] > 0).sum(1)))
sel = st[st.active & st.q_off.between(0.03, 0.40) & (st.ratio >= 2.5) & (st.npos >= 20)].index
sel = [s for s in sel if s in pack.index and pack[s] > 0]
print(f"items: {len(daily)} products; {int(st.active.sum())} active over the horizon; {len(sel)} pass the seasonal-intermittent filter")


def to_packs(row, u):
    x = row.values.astype(float) / u
    return np.where(row.values > 0, np.maximum(1, np.rint(x)), 0).astype(np.int64)


# exceptionally large one-off (wholesale) orders are treated as special orders served outside regular stock:
# daily demand is capped at the item's 99th percentile of positive daily demand in 2010; items whose cap exceeds
# 40 packs (a demand tail far outside a retail-style single-item model) are excluded
cap = {s: max(1.0, np.ceil(np.percentile(to_packs(daily.loc[s, d2010], pack[s])[to_packs(daily.loc[s, d2010], pack[s]) > 0], 99))) for s in sel}
n_before = len(sel)
sel = [s for s in sel if cap[s] <= 40]
print(f"{len(sel)} of {n_before} items have a 2010 99th-percentile daily demand <= 40 packs")
rng = np.random.default_rng(0)
if len(sel) > args.max_sku:
    sel = sorted(rng.choice(sel, args.max_sku, replace=False))
vol = lambda r: r.sum()
D10r = np.stack([to_packs(daily.loc[s, d2010], pack[s]) for s in sel]); D11r = np.stack([to_packs(daily.loc[s, d2011], pack[s]) for s in sel])
caps = np.array([cap[s] for s in sel])[:, None].astype(np.int64)
D10 = np.minimum(D10r, caps); D11 = np.minimum(D11r, caps)
print(f"capping keeps {D10.sum()/D10r.sum():.3f} of 2010 volume and {D11.sum()/D11r.sum():.3f} of 2011 volume")
Ddec = np.minimum(np.stack([to_packs(daily.loc[s, days[days < "2010-01-01"]], pack[s]) for s in sel]), caps)
np.savez(os.path.join(args.out, "series.npz"), D2010=D10, D2011=D11, D2009dec=Ddec, codes=np.array(sel),
         desc=np.array([desc.get(s, "") for s in sel]), pack=np.array([pack[s] for s in sel]), cap=caps[:, 0])
summary = dict(n_rows_raw=int(n0), n_rows_clean=int(len(df)), n_products=int(len(daily)), n_active=int(st.active.sum()),
               n_seasonal_intermittent=n_before, n_selected=len(sel), vol_kept_2010=float(D10.sum() / D10r.sum()),
               vol_kept_2011=float(D11.sum() / D11r.sum()), mean_daily_2010=float(D10.mean()), mean_daily_2011=float(D11.mean()),
               frac_pos_2010=float((D10 > 0).mean()), frac_pos_2011=float((D11 > 0).mean()),
               examples=[f"{s}: {desc.get(s, '')} (pack {pack[s]:g})" for s in sel[:15]])
json.dump(summary, open(os.path.join(args.out, "selection.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
