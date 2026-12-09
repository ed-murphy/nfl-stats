"""Schedule-adjusted power ratings, and next week's predicted lines.

A ridge regression fits every team score this season as

    points = league average + home field + team offense - opponent defense

so each team gets an offense rating (points per game it scores above an
average team, against an average defense) and a defense rating (points
per game it holds an average offense below average). The ridge penalty
shrinks ratings toward zero, which matters early in a season. Offense
plus defense is the team's net rating, and the gap between two teams'
net ratings plus home field is a predicted spread.

The left panel shows the ratings; the right compares the model's spread
for each of next week's games with the betting line.
"""

import matplotlib.pyplot as plt
import pandas as pd

from nflstats import load_schedules, regular_season
from nflstats.cli import base_parser, in_progress_note
from nflstats.models import fit_power_ratings
from nflstats.plotting import AXIS, INK_2, MUTED, SERIES, apply_style, finish, mean_lines, team_scatter, titles

parser = base_parser(__doc__)
parser.add_argument("--penalty", type=float, default=3.0,
                    help="ridge penalty; higher shrinks ratings more toward average (default 3)")
args = parser.parse_args()

season = load_schedules(args.season)
games = regular_season(season)
played = games[games["result"].notna()]
if played.empty:
    raise SystemExit(f"no completed games in {args.season} yet")

model = fit_power_ratings(games, args.penalty)
ratings, average, home_edge = model.ratings, model.average, model.home_edge
print(f"league average {average:.1f} points per team per game, home field {home_edge:+.1f}")
print(ratings.round(1).to_string())
print(f"fit: margins miss by {model.residual_sd:.1f} points (standard deviation) over {len(played)} games")

upcoming = games[games["result"].isna()]
predictions = pd.DataFrame()
if len(upcoming):
    week = upcoming["week"].min()
    nxt = upcoming[upcoming["week"] == week]
    predictions = pd.DataFrame({
        "game": (nxt["away_team"] + " @ " + nxt["home_team"]).to_numpy(),
        "model_spread": model.spread(nxt["home_team"], nxt["away_team"], nxt["location"] == "Neutral"),
        "vegas_spread": nxt["spread_line"].to_numpy(),
        "model_total": model.total(nxt["home_team"], nxt["away_team"]),
        "vegas_total": nxt["total_line"].to_numpy(),
    })
    predictions["edge"] = predictions["model_spread"] - predictions["vegas_spread"]
    print(f"\nweek {week} predictions (spread positive = home favored)")
    print(predictions.round(1).to_string(index=False))

apply_style()
fig, (left, right) = plt.subplots(1, 2, figsize=(17, 8.5), gridspec_kw={"width_ratios": [1.15, 1]})
team_scatter(left, ratings["offense"], ratings["defense"], pd.Series(ratings.index))
mean_lines(left, 0, 0)
left.set_xlabel("Offense: points per game above average  (right is better)")
left.set_ylabel("Defense: points per game held below average  (up is better)")
titles(left, f"Power ratings, {args.season}",
       "Ridge regression on every score this season, adjusted for opponents and home field." + in_progress_note(args.season))

if len(predictions):
    shown = predictions.iloc[::-1].reset_index(drop=True)
    for row, game in shown.iterrows():
        low, high = sorted([game["model_spread"], game["vegas_spread"]])
        right.plot([low, high], [row, row], color=AXIS, linewidth=2, zorder=1)
    right.scatter(shown["vegas_spread"], shown.index, color=MUTED, s=55, zorder=2, label="Betting line")
    right.scatter(shown["model_spread"], shown.index, color=SERIES[0], s=55, zorder=3, label="Model")
    right.axvline(0, color=AXIS, linewidth=1)
    right.set_yticks(shown.index, shown["game"])
    right.grid(axis="y", visible=False)
    right.spines["left"].set_visible(False)
    right.set_xlabel("Predicted home margin  (right of zero: home team favored)")
    right.legend(loc="lower right")
    for row, game in shown.iterrows():
        if abs(game["edge"]) >= 3:
            right.annotate(f"{game['edge']:+.1f}", (max(game["model_spread"], game["vegas_spread"]), row),
                           xytext=(10, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK_2)
    titles(right, f"Week {week}: model vs the line",
           "Gaps of 3+ points are labeled with the model's lean toward the home team.")
else:
    right.axis("off")
finish(fig, f"25_power_ratings_{args.season}", args.show)
