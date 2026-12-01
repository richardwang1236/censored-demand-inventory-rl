"""Real-data figure: Online Retail II transaction volume and the fitted surge regime.
Run from anywhere:  python figures/make_fig_real.py
Needs real/series.npz, real/traces.npz and real/cfg_real.json. Writes figures/fig_real.pdf (+ .png)."""
import argparse
import os, sys, json
import datetime as dt
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from env import Cfg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--data-dir", default="real")
parser.add_argument("--calibration-dir", help="use this directory for the 2010 fit and traces")
parser.add_argument("--out-dir", default="figures")
args = parser.parse_args()
OUT = args.out_dir
os.makedirs(OUT, exist_ok=True)
calibration_dir = args.calibration_dir or args.data_dir
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#efefef"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42})
T_ = dict(r1="(a) Online Retail II: selected items", r2="(b) Fitted surge regime, 2010",
          cal="calibration and tuning (2010)", test="test (2011)", season="Sep–Nov", model="fitted model",
          ylab2="P(surge on day t)", xlab2="day of year")

# ------------------------------------------------------------------ Figure 5: the real data and the calibrated model
S = np.load(os.path.join(args.data_dir, "series.npz"))
tr = np.load(os.path.join(calibration_dir, "traces.npz"))
cfg = json.load(open(os.path.join(calibration_dir, "cfg_real.json"))); c = Cfg(**cfg)
n_items = len(S["D2010"])
Dall = np.concatenate([S["D2009dec"], S["D2010"], S["D2011"]], 1).sum(0)       # 1 Dec 2009 - 9 Dec 2011
d0 = dt.date(2009, 12, 1); dates = [d0 + dt.timedelta(days=i) for i in range(len(Dall))]
wk = np.add.reduceat(Dall, np.arange(0, len(Dall), 7)); wdates = dates[::7]
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.9), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axs[0]
for y in (2010, 2011):
    ax.axvspan(dt.date(y, 9, 1), dt.date(y, 12, 1), color=BAND, lw=0, zorder=0)
ax.axvline(dt.date(2011, 1, 1), color=INK2, lw=0.7, ls="--")
ax.plot(wdates[:-1], wk[:-1], color=BLUE, lw=1.2)
ax.text(dt.date(2010, 6, 1), 0.97, T_["cal"], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.3, color=INK2)
ax.text(dt.date(2011, 6, 15), 0.97, T_["test"], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.3, color=INK2)
ax.set_ylabel(f"packs per week, {n_items} items"); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.set_ylim(0, wk[:-1].max() * 1.15)
ax.set_title(T_["r1"], loc="left")
ax = axs[1]
days = np.arange(365)
ax.axvspan(243, 334, color=BAND, lw=0, zorder=0)
ax.text(288.5, 0.97, T_["season"], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.3, color=INK2)
ax.plot(days, tr["gam"][:, :, 1].mean(0), color=ORANGE, lw=0.9, label=f"posterior, {n_items} items")
ax.plot(days, c.pi_day(days), color=BLUE, lw=1.5, label=T_["model"])
ax.set_xlim(0, 364); ax.set_xticks([0, 60, 120, 180, 243, 334]); ax.set_ylim(0, 0.7)
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_xlabel(T_["xlab2"]); ax.set_ylabel(T_["ylab2"])
ax.legend(loc="upper left", handlelength=1.4)
ax.set_title(T_["r2"], loc="left")
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(f"{OUT}/fig_real.pdf"); fig.savefig(f"{OUT}/fig_real.png", dpi=200)
print("written", os.path.join(OUT, "fig_real.pdf"))
