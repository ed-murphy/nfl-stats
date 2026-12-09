"""Elo ratings: a simple model of team strength built only from final scores.

Every team starts 1999 at 1505. After each game (playoffs included) the
winner takes rating points from the loser: more for an upset and more for
a bigger margin. Between seasons each rating is pulled a third of the way
back to average. 25 Elo points is worth about one point on the scoreboard,
so the gap between two teams (plus home field) is a predicted spread.

The subtitle scores the model against the closing betting line over the
backtest seasons, and the next week's predictions are printed.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nflstats import load_schedules
from nflstats.cli import base_parser
from nflstats.plotting import AXIS, INK_2, NEGATIVE, POSITIVE, apply_style, finish, titles

MEAN = 1505
K = 20
HOME = 40  # home-field advantage in Elo points, about 1.6 points of spread
REVERT = 1 / 3
PER_POINT = 25

parser = base_parser(__doc__)
parser.add_argument("--backtest-from", type=int, default=2010, help="first season scored in the backtest (default 2010)")
args = parser.parse_args()

games = load_schedules()
# Relocated franchises keep their rating.
moved = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
games = games.assign(home_team=games["home_team"].replace(moved), away_team=games["away_team"].replace(moved))
games = games[games["season"] <= args.season].sort_values(["season", "week", "gameday", "gametime"])
games = games.reset_index(drop=True)

ratings: dict[str, float] = {}
season_seen = None
pre_diff = np.full(len(games), np.nan)  # home-minus-away Elo before kickoff, home field included
for i, game in games.iterrows():
    if game["season"] != season_seen:
        season_seen = game["season"]
        ratings = {team: MEAN + (rating - MEAN) * (1 - REVERT) for team, rating in ratings.items()}
    home, away = game["home_team"], game["away_team"]
    home_elo, away_elo = ratings.get(home, MEAN), ratings.get(away, MEAN)
    diff = home_elo - away_elo + (0 if game["location"] == "Neutral" else HOME)
    pre_diff[i] = diff
    if pd.isna(game["result"]):
        continue
    expected = 1 / (1 + 10 ** (-diff / 400))
    actual = 0.5 if game["result"] == 0 else float(game["result"] > 0)
    winner_diff = diff if game["result"] > 0 else -diff
    # Margin-of-victory multiplier, damped when the favorite wins (from FiveThirtyEight's NFL Elo).
    mov = math.log(abs(game["result"]) + 1) * 2.2 / (winner_diff * 0.001 + 2.2)
    shift = K * mov * (actual - expected)
    ratings[home] = home_elo + shift
    ratings[away] = away_elo - shift

games["elo_spread"] = pre_diff / PER_POINT

# Backtest: completed games with a closing line, from --backtest-from on.
done = games[games["result"].notna() & games["spread_line"].notna() & (games["season"] >= args.backtest_from)]
decided = done[done["result"] != 0]
elo_pick = (np.sign(decided["elo_spread"]) == np.sign(decided["result"])).mean()
line_pick = (np.sign(decided["spread_line"]) == np.sign(decided["result"])).mean()
elo_error = (done["elo_spread"] - done["result"]).abs().mean()
line_error = (done["spread_line"] - done["result"]).abs().mean()
print(f"backtest {args.backtest_from}-{args.season}, {len(done)} games")
print(f"  picks the winner:  Elo {elo_pick:.1%}   closing line {line_pick:.1%}")
print(f"  average miss:      Elo {elo_error:.1f} pts   closing line {line_error:.1f} pts")

this_season = games[games["season"] == args.season]
active = set(this_season["home_team"]) | set(this_season["away_team"])
current = pd.Series({team: ratings[team] for team in active}).sort_values(ascending=False)

upcoming = this_season[this_season["result"].isna()]
if len(upcoming):
    week = upcoming["week"].min()
    nxt = upcoming[upcoming["week"] == week]
    print(f"\nweek {week} predictions (positive = home favored)")
    print(pd.DataFrame({"game": nxt["away_team"] + " @ " + nxt["home_team"], "elo_spread": nxt["elo_spread"].round(1),
                        "vegas_spread": nxt["spread_line"]}).to_string(index=False))
print("\ncurrent ratings")
print(current.round(0).astype(int).to_string())

apply_style()
fig, ax = plt.subplots(figsize=(9, 9.5))
shown = current.iloc[::-1]
ax.barh(shown.index, shown - MEAN, left=MEAN, height=0.72,
        color=[POSITIVE if value >= MEAN else NEGATIVE for value in shown])
ax.axvline(MEAN, color=AXIS, linewidth=1)
for team, value in shown.items():
    points = (value - MEAN) / PER_POINT
    ax.text(value + (4 if value >= MEAN else -4), team, f"{value:.0f}  ({points:+.1f})", va="center",
            ha="left" if value >= MEAN else "right", fontsize=8.5, color=INK_2)
ax.grid(axis="y", visible=False)
ax.spines["left"].set_visible(False)
ax.margins(y=0.01)
reach = max(abs(current - MEAN)) * 1.3
ax.set_xlim(MEAN - reach, MEAN + reach)
ax.set_xlabel(f"Elo rating  (average {MEAN}; in brackets, points better than an average team)")
titles(ax, f"Elo ratings, {args.season}",
       f"Since {args.backtest_from}: picked {elo_pick:.1%} of winners (closing line {line_pick:.1%}); "
       f"average miss {elo_error:.1f} pts (line {line_error:.1f}).")
finish(fig, f"24_elo_ratings_{args.season}", args.show)
