"""From point spread to win probability.

How often does a 3-point favorite actually win? This fits a one-parameter
logistic model, P(favorite wins) = 1 / (1 + exp(-b * spread)), to every game
with a closing line in the season range, and draws it over the actual win
rate at each spread. A pick'em is 50% by construction. Ties are left out.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from nflstats import load_schedules
from nflstats.cli import base_parser
from nflstats.plotting import AXIS, INK_2, SERIES, apply_style, finish, titles

args = base_parser(__doc__, start=2006).parse_args()

games = load_schedules(range(args.start, args.end + 1))
games = games[games["result"].notna() & games["spread_line"].notna() & (games["result"] != 0)]
games = games[games["spread_line"] != 0]
spread = games["spread_line"].abs().to_numpy()
favorite_won = (np.sign(games["spread_line"]) == np.sign(games["result"])).astype(float).to_numpy()

# Newton's method for the single logistic slope (no intercept).
b = 0.1
for _ in range(25):
    p = 1 / (1 + np.exp(-b * spread))
    b += np.sum(spread * (favorite_won - p)) / np.sum(spread**2 * p * (1 - p))
predict = lambda x: 1 / (1 + np.exp(-b * np.asarray(x, dtype=float)))  # noqa: E731

binned = pd.DataFrame({"spread": spread, "won": favorite_won}).groupby("spread")["won"].agg(["mean", "size"])
binned = binned[binned["size"] >= 30]
table = pd.DataFrame({"model": predict(binned.index), "actual": binned["mean"], "games": binned["size"]})
print(f"{len(games)} games, {args.start}-{args.end}; slope b = {b:.4f}")
print(table.round(3).to_string())

apply_style()
fig, ax = plt.subplots(figsize=(10, 6.5))
xs = np.linspace(0, binned.index.max() + 0.5, 200)
ax.scatter(binned.index, binned["mean"], s=binned["size"] / binned["size"].max() * 260 + 15,
           color=SERIES[0], alpha=0.35, edgecolors="none", zorder=2, label="Actual win rate (dot size = games)")
ax.plot(xs, predict(xs), color=SERIES[0], zorder=3, label="Logistic model")
ax.axhline(0.5, color=AXIS, linewidth=1)
for key in [3, 7, 10, 14]:
    if key <= xs.max():
        ax.annotate(f"{key}-pt favorite: {predict(key):.0%}", (key, predict(key)), xytext=(8, -14),
                    textcoords="offset points", fontsize=9, color=INK_2)
        ax.scatter([key], [predict(key)], color=SERIES[0], s=22, zorder=4)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_ylim(0.45, 1.0)
ax.set_xlim(0, xs.max())
ax.set_xlabel("Closing point spread (points the favorite is giving)")
ax.set_ylabel("Favorite wins")
ax.legend(loc="lower right")
titles(ax, "How often the favorite wins",
       f"{len(games):,} games with a closing line, {args.start}-{args.end}, playoffs included. Ties and pick'ems left out.")
finish(fig, f"28_spread_win_probability_{args.start}_{args.end}", args.show)
