"""Flag football: net penalty yards per game.

Penalty yards drawn from opponents minus penalty yards committed, per game.
Counts accepted penalties only (declined and offsetting flags carry no
yards). Labels show how many flags per game each team commits and draws.
"""

import matplotlib.pyplot as plt
import pandas as pd

from nflstats import load_pbp, regular_season
from nflstats.cli import base_parser, in_progress_note
from nflstats.plotting import apply_style, diverging_barh, finish, titles

args = base_parser(__doc__).parse_args()

columns = ["season_type", "game_id", "posteam", "defteam", "penalty", "penalty_team", "penalty_yards"]
pbp = regular_season(load_pbp(args.season, columns=columns))
flags = pbp[(pbp["penalty"] == 1) & pbp["penalty_team"].notna() & (pbp["penalty_yards"] > 0)]
flags = flags[flags["posteam"].notna() & flags["defteam"].notna()]
drew = flags["defteam"].where(flags["penalty_team"] == flags["posteam"], flags["posteam"])

events = pd.concat([
    pd.DataFrame({"team": flags["penalty_team"], "kind": "committed", "yards": flags["penalty_yards"]}),
    pd.DataFrame({"team": drew, "kind": "drawn", "yards": flags["penalty_yards"]}),
])
games = pd.concat([pbp[["game_id", "posteam"]].rename(columns={"posteam": "team"}),
                   pbp[["game_id", "defteam"]].rename(columns={"defteam": "team"})]).dropna()
games = games.drop_duplicates().groupby("team").size()

yards = events.pivot_table(index="team", columns="kind", values="yards", aggfunc="sum").div(games, axis=0)
count = events.pivot_table(index="team", columns="kind", values="yards", aggfunc="size").div(games, axis=0)
net = (yards["drawn"] - yards["committed"]).sort_values(ascending=False)
table = pd.DataFrame({"net_yards": net, "yards_committed": yards["committed"], "yards_drawn": yards["drawn"],
                      "flags_committed": count["committed"], "flags_drawn": count["drawn"]}).loc[net.index]
print(table.round(1).to_string())

labels = [f"{team}  {table.at[team, 'flags_committed']:.1f} / {table.at[team, 'flags_drawn']:.1f}" for team in net.index]

apply_style()
fig, ax = plt.subplots(figsize=(9, 9.5))
diverging_barh(ax, net.set_axis(labels), fmt="{:+.1f}")
ax.set_xlabel("Penalty yards drawn minus committed, per game")
titles(ax, f"Net penalty yards, {args.season}",
       "Accepted penalties, regular season. Labels: flags committed / drawn per game." + in_progress_note(args.season))
finish(fig, f"23_penalty_yards_{args.season}", args.show)
