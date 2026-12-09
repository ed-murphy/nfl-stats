"""Playoff odds: simulate the rest of the regular season thousands of times.

Each team's strength comes from the schedule-adjusted power ratings (the
same model as script 25). Every remaining game is simulated as the
predicted margin plus random noise with a standard deviation of
``--noise`` points (about 13.5 fits NFL history). Each simulated season is
then seeded the NFL way: four division winners plus three wild cards per
conference, the best record taking the #1 seed and the only bye.

Tiebreakers are simplified to point differential, then a coin flip; the
NFL's head-to-head and common-games rules are not modeled. Ratings are held
fixed for the rest of the season, so the odds are a little overconfident
about who is good.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from nflstats import load_schedules, load_teams, regular_season
from nflstats.cli import base_parser, in_progress_note
from nflstats.models import fit_power_ratings
from nflstats.plotting import INK_2, ORDINAL, apply_style, finish, titles

parser = base_parser(__doc__)
parser.add_argument("--sims", type=int, default=20000, help="number of simulated seasons (default 20000)")
parser.add_argument("--noise", type=float, default=13.5, help="standard deviation of a game's margin around the prediction")
parser.add_argument("--penalty", type=float, default=3.0, help="ridge penalty for the ratings (default 3)")
parser.add_argument("--seed", type=int, default=2026, help="random seed, for repeatable odds")
args = parser.parse_args()

games = regular_season(load_schedules(args.season))
model = fit_power_ratings(games, args.penalty)
played = games[games["result"].notna()]
left = games[games["result"].isna()]

teams = sorted(model.ratings.index)
col = {team: i for i, team in enumerate(teams)}
info = load_teams().drop_duplicates("team_abbr").set_index("team_abbr").loc[teams, ["team_conf", "team_division"]]

# Results so far: wins (ties count half) and point differential.
wins = np.zeros(len(teams))
diff = np.zeros(len(teams))
for game in played.itertuples():
    h, a = col[game.home_team], col[game.away_team]
    wins[h] += 1 if game.result > 0 else 0.5 if game.result == 0 else 0
    wins[a] += 1 if game.result < 0 else 0.5 if game.result == 0 else 0
    diff[h] += game.result
    diff[a] -= game.result

rng = np.random.default_rng(args.seed)
margins = model.spread(left["home_team"], left["away_team"], left["location"] == "Neutral")
sim = margins + rng.normal(0, args.noise, size=(args.sims, len(left)))  # home margin, sims x games
home_idx = left["home_team"].map(col).to_numpy()
away_idx = left["away_team"].map(col).to_numpy()
sim_wins = np.tile(wins, (args.sims, 1))
sim_diff = np.tile(diff, (args.sims, 1))
for g, (h, a) in enumerate(zip(home_idx, away_idx)):
    sim_wins[:, h] += sim[:, g] > 0
    sim_wins[:, a] += sim[:, g] < 0
    sim_diff[:, h] += sim[:, g]
    sim_diff[:, a] -= sim[:, g]

# Sort key: wins, then point differential, then a coin flip.
key = sim_wins + sim_diff * 1e-4 + rng.random(sim_wins.shape) * 1e-8
division_win = np.zeros_like(key, dtype=bool)
playoffs = np.zeros_like(key, dtype=bool)
top_seed = np.zeros_like(key, dtype=bool)
rows = np.arange(args.sims)
for conf in ["AFC", "NFC"]:
    in_conf = np.flatnonzero(info["team_conf"].to_numpy() == conf)
    for division in info.loc[info["team_conf"] == conf, "team_division"].unique():
        members = np.flatnonzero(info["team_division"].to_numpy() == division)
        winner = members[np.argmax(key[:, members], axis=1)]
        division_win[rows, winner] = True
    champs = np.where(division_win[:, in_conf], key[:, in_conf], -np.inf)
    top_seed[rows, in_conf[np.argmax(champs, axis=1)]] = True
    others = np.where(division_win[:, in_conf], -np.inf, key[:, in_conf])
    wild = in_conf[np.argsort(-others, axis=1)[:, :3]]
    playoffs[rows[:, None], wild] = True
playoffs |= division_win

odds = pd.DataFrame({
    "conf": info["team_conf"], "division": info["team_division"], "wins_now": wins,
    "proj_wins": sim_wins.mean(axis=0), "rating": model.ratings.loc[teams, "net"],
    "division_odds": division_win.mean(axis=0), "playoff_odds": playoffs.mean(axis=0),
    "top_seed_odds": top_seed.mean(axis=0),
}, index=teams)
odds = odds.sort_values(["division", "playoff_odds"], ascending=[True, False])
print(f"{args.sims:,} simulations of {len(left)} remaining games")
print(odds.round(3).to_string())

apply_style()
fig, axes = plt.subplots(1, 2, figsize=(14, 10))
for ax, conf in zip(axes, ["AFC", "NFC"]):
    block = odds[odds["conf"] == conf]
    y, labels, positions = 0.0, [], []
    for division, group in block.groupby("division", sort=True):
        ax.text(0, y - 0.15, division, ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=INK_2)
        y += 0.55
        for team, row in group.iterrows():
            ax.barh(y, row["playoff_odds"], color=ORDINAL[0], height=0.72)
            ax.barh(y, row["division_odds"], color=ORDINAL[2], height=0.72)
            ax.text(row["playoff_odds"] + 0.015, y, f"{row['playoff_odds']:.0%}   proj {row['proj_wins']:.1f} wins",
                    va="center", fontsize=8.5, color=INK_2)
            labels.append(team)
            positions.append(y)
            y += 1
        y += 0.6
    ax.set_yticks(positions, labels)
    ax.set_ylim(y - 0.6, -0.9)
    ax.set_xlim(0, 1.35)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
axes[1].legend(handles=[Patch(color=ORDINAL[2], label="Wins the division"),
                        Patch(color=ORDINAL[0], label="Makes the playoffs")], loc="lower right")
titles(axes[0], f"Playoff odds, {args.season}",
       f"{args.sims:,} simulations of the {len(left)} remaining games using schedule-adjusted power ratings. "
       "Tiebreakers simplified." + in_progress_note(args.season))
axes[0].texts[-1].set_in_layout(False)  # let the subtitle run across both panels
finish(fig, f"29_playoff_odds_{args.season}", args.show)
