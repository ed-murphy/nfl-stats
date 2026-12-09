"""Shared team-strength models used by the model scripts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PowerRatings:
    """Schedule-adjusted ratings from :func:`fit_power_ratings`.

    ``ratings`` has ``offense``, ``defense`` and ``net`` columns in points per
    game relative to an average team, indexed by team and sorted by ``net``.
    """

    ratings: pd.DataFrame
    average: float  # points per team per game
    home_edge: float  # points of home-field advantage in the margin
    residual_sd: float  # spread of actual margins around predicted ones

    def spread(self, home: pd.Series, away: pd.Series, neutral: pd.Series | None = None) -> np.ndarray:
        """Predicted home-minus-away margin for each game."""
        edge = np.full(len(home), self.home_edge) if neutral is None else np.where(neutral, 0.0, self.home_edge)
        net = self.ratings["net"]
        return net.loc[home].to_numpy() - net.loc[away].to_numpy() + edge

    def total(self, home: pd.Series, away: pd.Series) -> np.ndarray:
        """Predicted combined points for each game."""
        r = self.ratings
        return (2 * self.average + r.loc[home, "offense"].to_numpy() + r.loc[away, "offense"].to_numpy()
                - r.loc[home, "defense"].to_numpy() - r.loc[away, "defense"].to_numpy())


def fit_power_ratings(games: pd.DataFrame, penalty: float = 3.0) -> PowerRatings:
    """Ridge regression of every team score in ``games`` (a schedule table).

    Each score is modeled as ``average + home edge/2 (or -/2 for the visitor)
    + team offense - opponent defense``. ``penalty`` shrinks the team terms
    toward zero; the average and home edge are not shrunk. Games without a
    result are ignored, but every team that appears in ``games`` gets a rating.
    """
    played = games[games["result"].notna()]
    if played.empty:
        raise ValueError("no completed games to fit")
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)

    rows, points = [], []
    for game in played.itertuples():
        home_field = 0.0 if game.location == "Neutral" else 1.0
        for team, opp, scored, sign in [(game.home_team, game.away_team, game.home_score, 1),
                                        (game.away_team, game.home_team, game.away_score, -1)]:
            row = np.zeros(2 + 2 * n)
            row[0] = 1
            row[1] = home_field * sign / 2
            row[2 + index[team]] = 1
            row[2 + n + index[opp]] = -1
            rows.append(row)
            points.append(scored)
    X, y = np.array(rows), np.array(points, dtype=float)
    ridge = np.diag([0.0, 0.0] + [penalty] * (2 * n))
    coef = np.linalg.solve(X.T @ X + ridge, X.T @ y)

    ratings = pd.DataFrame({"offense": coef[2:2 + n], "defense": coef[2 + n:]}, index=teams)
    ratings["net"] = ratings["offense"] + ratings["defense"]
    model = PowerRatings(ratings.sort_values("net", ascending=False), coef[0], coef[1], 0.0)
    predicted = model.spread(played["home_team"], played["away_team"], played["location"] == "Neutral")
    model.residual_sd = float(np.std(played["result"].to_numpy() - predicted))
    return model
