"""Big plays: explosive play rate on offense vs allowed on defense.

An explosive play is a run of 10+ yards or a completed pass of 20+ yards.
They are a large share of how drives turn into points, and a defense that
gives them up has a hard time getting off the field.
"""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from nflstats import load_pbp, scrimmage_plays
from nflstats.cli import base_parser, in_progress_note
from nflstats.plotting import apply_style, corner_notes, finish, mean_lines, team_scatter, titles

args = base_parser(__doc__).parse_args()

columns = ["season_type", "posteam", "defteam", "pass", "rush", "epa", "yards_gained"]
plays = scrimmage_plays(load_pbp(args.season, columns=columns))
threshold = plays["pass"].map({1: 20}).fillna(10)
plays = plays.assign(explosive=plays["yards_gained"] >= threshold)

offense = plays.groupby("posteam")["explosive"].mean().rename("offense")
defense = plays.groupby("defteam")["explosive"].mean().rename("defense")
teams = offense.to_frame().join(defense).reset_index(names="team")
print(teams.sort_values("offense", ascending=False).round(3).to_string(index=False))

apply_style()
fig, ax = plt.subplots(figsize=(10, 8))
team_scatter(ax, teams["offense"], teams["defense"], teams["team"])
mean_lines(ax, teams["offense"].mean(), teams["defense"].mean())
ax.invert_yaxis()  # allowing fewer is better, so put stingy defenses on top
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_xlabel("Offense: share of plays that are explosive  (right is better)")
ax.set_ylabel("Defense: share of plays allowed that are explosive  (up is better)")
corner_notes(ax, top_right="Hits big plays, prevents them", bottom_left="Gives up big plays, rarely hits them",
             top_left="Prevents big plays, rarely hits them", bottom_right="Trades big plays both ways")
titles(ax, f"Explosive plays, {args.season}",
       "Runs of 10+ yards and passes of 20+ yards, as a share of plays. Regular season." + in_progress_note(args.season))
finish(fig, f"22_explosive_plays_{args.season}", args.show)
