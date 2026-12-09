"""Turnovers: takeaways vs giveaways per game.

Interceptions and lost fumbles on runs and passes, per game, for every
team (special-teams fumbles are left out). Teams up and to
the right protect the ball and take it away; the diagonal lines mark a
turnover margin of +1, 0 and -1 per game.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nflstats import load_pbp, regular_season
from nflstats.cli import base_parser, in_progress_note
from nflstats.plotting import AXIS, apply_style, corner_notes, finish, team_scatter, titles

args = base_parser(__doc__).parse_args()

columns = ["season_type", "game_id", "posteam", "defteam", "interception", "fumble_lost", "play_type"]
pbp = regular_season(load_pbp(args.season, columns=columns))
pbp = pbp[pbp["posteam"].notna() & pbp["defteam"].notna()]
games = pd.concat([pbp[["game_id", "posteam"]].set_axis(["game_id", "team"], axis=1),
                   pbp[["game_id", "defteam"]].set_axis(["game_id", "team"], axis=1)])
games = games.drop_duplicates().groupby("team").size()
pbp = pbp[pbp["play_type"].isin(["pass", "run"])]
pbp = pbp.assign(turnover=pbp["interception"].fillna(0) + pbp["fumble_lost"].fillna(0))

giveaways = pbp.groupby("posteam")["turnover"].sum() / games
takeaways = pbp.groupby("defteam")["turnover"].sum() / games
teams = pd.DataFrame({"giveaways": giveaways, "takeaways": takeaways, "games": games})
teams["margin"] = teams["takeaways"] - teams["giveaways"]
teams = teams.sort_values("margin", ascending=False)
print(teams.round(2).to_string())

apply_style()
fig, ax = plt.subplots(figsize=(10, 8))
low = min(teams["giveaways"].min(), teams["takeaways"].min()) - 0.15
high = max(teams["giveaways"].max(), teams["takeaways"].max()) + 0.15
span = np.array([low - 1, high + 1])
for margin in [-1, 0, 1]:
    ax.plot(span, span + margin, color=AXIS, linewidth=1, linestyle=(0, (4, 3)) if margin else "-", zorder=1)
ax.set_xlim(low, high)
ax.set_ylim(low, high)
ax.invert_xaxis()  # fewer giveaways is better, so put careful offenses on the right
team_scatter(ax, teams["giveaways"], teams["takeaways"], pd.Series(teams.index))
ax.set_xlabel("Giveaways per game  (right is better)")
ax.set_ylabel("Takeaways per game  (up is better)")
corner_notes(ax, top_right="Protects it and takes it", bottom_left="Gives it away, rarely takes it")
titles(ax, f"Turnover margin, {args.season}",
       "Interceptions and lost fumbles on runs and passes, per game. Diagonals mark margins of +1, 0 and -1."
       + in_progress_note(args.season))
finish(fig, f"26_turnover_margin_{args.season}", args.show)
