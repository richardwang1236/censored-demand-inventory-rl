"""Real-data pipeline, part 1: UCI Online Retail II -> daily demand traces of seasonal, intermittent SKUs.

Data: Chen (2012), "Online Retail II", UCI Machine Learning Repository, doi:10.24432/C5CG6D. All transactions of a
UK-based online gift wholesaler, 1 Dec 2009 - 9 Dec 2011 (two sheets: "Year 2009-2010", "Year 2010-2011").

Cleaning: drop cancellations (invoice starting with 'C'), non-positive quantities or prices, and non-product
stock codes (postage, fees, manual adjustments, ...); also drop an order line when the same customer cancelled the
same quantity of the same item later (that order never shipped). Demand of an item on a day = total quantity
ordered that day. Each item's demand is expressed in its own 'pack' unit = the median quantity per order line in the
calibration year, so that all items share one cost scale (a positive day stays >= 1 pack).

SKU selection:
  * sold in Dec 2009/Jan 2010 (the legacy reproduction also requires a sale in Nov 2011)
  * intermittent off-season: positive demand on 3-40% of the days Jan-Aug 2010
  * seasonal: mean daily demand Sep-Nov 2010 at least 2.5x the Jan-Aug 2010 mean
  * at least 20 days with positive demand in 2010
  * 99th percentile of positive daily demand in 2010 <= 40 packs (demand above it = special orders, capped)
With --strict-time-split, clean the two periods separately and freeze the SKU set, pack sizes, and caps
from data available by the end of 2010. Also write calibration/series.npz without any 2011 observations.
The 2011 cleaned outcomes are for historical replay, with cancellation matching contained within 2011.
"""
import argparse, io, json, os, zipfile
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="online_retail_II.xlsx / .csv, or the UCI .zip")
ap.add_argument("--out", default="real")
ap.add_argument("--max_sku", type=int, default=200)
ap.add_argument("--strict-time-split", action="store_true")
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


def clean_orders(period):
    period = period.drop_duplicates().copy()
    period["Invoice"] = period["Invoice"].astype(str)
    period["StockCode"] = period["StockCode"].astype(str).str.strip().str.upper()
    period["day"] = period["InvoiceDate"].dt.normalize()
    cancelled = period["Invoice"].str.startswith("C") | (period["Quantity"] < 0)
    cancel = period.loc[cancelled & period["Customer ID"].notna()].copy()
    orders = period.loc[~cancelled & (period["Quantity"] > 0) & (period["Price"] > 0)
                        & period["StockCode"].str.match(r"^\d{5}[A-Z]{0,2}$")]
    # Match each cancellation to an earlier order only in the supplied period.
    cancel["q"] = -cancel["Quantity"]
    key = ["Customer ID", "StockCode"]
    matches = orders.loc[orders["Customer ID"].notna()].reset_index().merge(
        cancel[key + ["q", "InvoiceDate"]].rename(columns={"InvoiceDate": "cdate"}),
        left_on=key + ["Quantity"], right_on=key + ["q"])
    matches = matches[matches["cdate"] >= matches["InvoiceDate"]]
    drop_idx = matches.drop_duplicates(subset=key + ["q", "cdate"])["index"].unique()
    return orders.drop(index=drop_idx), len(drop_idx)


source = read_any(args.src).rename(
    columns={"InvoiceNo": "Invoice", "UnitPrice": "Price", "CustomerID": "Customer ID"})
# Excel already supplies datetimes, while CSV inputs require parsing. Split before cleaning.
source["InvoiceDate"] = pd.to_datetime(source["InvoiceDate"], format="mixed")
n0 = len(source)
if args.strict_time_split:
    cutoff = pd.Timestamp("2011-01-01")
    prior = source.loc[source["InvoiceDate"] < cutoff]
    held_out = source.loc[(source["InvoiceDate"] >= cutoff) & (source["InvoiceDate"] < "2011-12-10")]
    df, removed_prior = clean_orders(prior)
    test_df, removed_test = clean_orders(held_out)
    n_clean = len(df) + len(test_df)
    audit = dict(cutoff_exclusive=str(cutoff.date()), fit_raw_rows=len(prior), fit_clean_rows=len(df),
                 replay_raw_rows=len(held_out), replay_clean_rows=len(test_df),
                 fit_matched_cancellations=removed_prior, replay_matched_cancellations=removed_test)
    print(json.dumps(audit), flush=True)
else:
    df, removed = clean_orders(source)
    test_df = df
    n_clean = len(df)
    audit = {}
    print(f"rows {n0} -> {len(df)} after cleaning ({removed} cancelled order lines removed)", flush=True)

days = pd.date_range("2009-12-01", "2011-12-09", freq="D")
d2010 = pd.date_range("2010-01-01", "2010-12-31", freq="D"); d2011 = pd.date_range("2011-01-01", "2011-12-09", freq="D")
calibration_days = days[days < "2011-01-01"]
selection_days = calibration_days if args.strict_time_split else days
daily = df.groupby(["StockCode", "day"])["Quantity"].sum().unstack(fill_value=0).reindex(columns=selection_days, fill_value=0)
desc = df.groupby("StockCode")["Description"].agg(lambda s: s.dropna().astype(str).mode().iloc[0] if s.notna().any() else "")
pack = df[(df["day"] >= d2010[0]) & (df["day"] <= d2010[-1])].groupby("StockCode")["Quantity"].median()

off = (daily.columns >= "2010-01-01") & (daily.columns < "2010-09-01")
ins = (daily.columns >= "2010-09-01") & (daily.columns < "2010-12-01")
y10 = (daily.columns >= "2010-01-01") & (daily.columns <= "2010-12-31")
early = daily.columns < "2010-02-01"
active = daily.loc[:, early].sum(axis=1) > 0
if not args.strict_time_split:
    late = (daily.columns >= "2011-11-01") & (daily.columns < "2011-12-01")
    active &= daily.loc[:, late].sum(axis=1) > 0
st = pd.DataFrame(dict(
    active=active,
    q_off=(daily.loc[:, off] > 0).mean(axis=1),
    ratio=daily.loc[:, ins].mean(axis=1) / np.maximum(daily.loc[:, off].mean(axis=1), 1e-9),
    npos=(daily.loc[:, y10] > 0).sum(axis=1)))
sel = st[st.active & st.q_off.between(0.03, 0.40) & (st.ratio >= 2.5) & (st.npos >= 20)].index
sel = [s for s in sel if s in pack.index and pack[s] > 0]
print(f"items: {len(daily)} products; {int(st.active.sum())} pass the activity filter; {len(sel)} pass the seasonal-intermittent filter")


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
n_eligible = len(sel)
if len(sel) > args.max_sku:
    sel = sorted(rng.choice(sel, args.max_sku, replace=False))
test_daily = test_df.groupby(["StockCode", "day"])["Quantity"].sum().unstack(fill_value=0)
test_daily = test_daily.reindex(index=sel, columns=d2011, fill_value=0)
D10r = np.stack([to_packs(daily.loc[s, d2010], pack[s]) for s in sel])
D11r = np.stack([to_packs(test_daily.loc[s], pack[s]) for s in sel])
caps = np.array([cap[s] for s in sel])[:, None].astype(np.int64)
D10 = np.minimum(D10r, caps); D11 = np.minimum(D11r, caps)
kept_2010 = float(D10.sum() / D10r.sum())
kept_2011 = float(D11.sum() / D11r.sum()) if D11r.any() else None
print(f"fractions of volume after capping: 2010 {kept_2010}, 2011 {kept_2011}")
Ddec = np.minimum(np.stack([to_packs(daily.loc[s, days[days < "2010-01-01"]], pack[s]) for s in sel]), caps)
train_data = dict(D2010=D10, D2009dec=Ddec, codes=np.array(sel),
                  desc=np.array([desc.get(s, "") for s in sel]),
                  pack=np.array([pack[s] for s in sel]), cap=caps[:, 0])
np.savez(os.path.join(args.out, "series.npz"), **train_data, D2011=D11)
if args.strict_time_split:
    calibration = os.path.join(args.out, "calibration")
    os.makedirs(calibration, exist_ok=True)
    np.savez(os.path.join(calibration, "series.npz"), **train_data)
summary = dict(n_rows_raw=int(n0), n_rows_clean=int(n_clean), n_products=int(len(daily)), n_active=int(st.active.sum()),
               n_seasonal_intermittent=n_before, n_selected=len(sel), vol_kept_2010=kept_2010,
               vol_kept_2011=kept_2011, mean_daily_2010=float(D10.mean()), mean_daily_2011=float(D11.mean()),
               frac_pos_2010=float((D10 > 0).mean()), frac_pos_2011=float((D11 > 0).mean()),
               examples=[f"{s}: {desc.get(s, '')} (pack {pack[s]:g})" for s in sel[:15]])
if args.strict_time_split:
    summary.update(audit, n_eligible_after_cap=n_eligible, n_zero_replay_skus=int((D11.sum(1) == 0).sum()))
json.dump(summary, open(os.path.join(args.out, "selection.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
