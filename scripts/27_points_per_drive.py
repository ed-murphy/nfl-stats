"""Points per drive: offense scored vs defense allowed.

Points per game depends on pace; points per drive does not, so it is a
cleaner read of how good each unit is. A drive's points are what the
offense added to its score before it lost the ball, extra points included.
Drives that ran out the half are left out, since most are kneel-downs.
"""

import matplotlib.pyplot as plt
import pandas as pd

from nflstats import load_pbp, regular_season
from nflstats.cli import base_parser, in_progress_note
from nflstats.plotting import apply_style, corner_notes, finish, mean_lines, team_scatter, titles

args = base_parser(__doc__).parse_args()

columns = ["season_type", "game_id", "posteam", "defteam", "fixed_drive", "fixed_drive_result",
           "posteam_score", "posteam_score_post"]
pbp = regular_season(load_pbp(args.season, columns=columns))
pbp = pbp[pbp["posteam"].notna() & pbp["fixed_drive"].notna() & (pbp["fixed_drive_result"] != "End of half")]

drives = pbp.groupby(["game_id", "fixed_drive"]).agg(
    posteam=("posteam", "first"), defteam=("defteam", "first"), result=("fixed_drive_result", "first"),
    start=("posteam_score", "min"), end=("posteam_score_post", "max"))
drives["points"] = (drives["end"] - drives["start"]).clip(lower=0)

offense = drives.groupby("posteam").agg(off_ppd=("points", "mean"), off_drives=("points", "size"),
                                        off_td=("result", lambda r: (r == "Touchdown").mean()))
defense = drives.groupby("defteam").agg(def_ppd=("points", "mean"),
                                        def_td=("result", lambda r: (r == "Touchdown").mean()))
teams = offense.join(defense)
teams["net"] = teams["off_ppd"] - teams["def_ppd"]
print(teams.sort_values("net", ascending=False).round(2).to_string())

apply_style()
fig, ax = plt.subplots(figsize=(10, 8))
team_scatter(ax, teams["off_ppd"], teams["def_ppd"], pd.Series(teams.index))
mean_lines(ax, teams["off_ppd"].mean(), teams["def_ppd"].mean())
ax.invert_yaxis()  # allowing fewer is better, so put good defenses on top
ax.set_xlabel("Offense: points per drive  (right is better)")
ax.set_ylabel("Defense: points per drive allowed  (up is better)")
corner_notes(ax, top_right="Scores and stops", bottom_left="Neither scores nor stops",
             top_left="Defense carries", bottom_right="Offense carries")
titles(ax, f"Points per drive, {args.season}",
       "Regular season, excluding drives that ran out the half. Dashed lines are league averages."
       + in_progress_note(args.season))
finish(fig, f"27_points_per_drive_{args.season}", args.show)
