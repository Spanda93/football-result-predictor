from datetime import date
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

B = joblib.load(Path(__file__).parent / "bundle.joblib")
NEW, HOME_ADV, full = B["NEW"], B["HOME_ADV"], B["full"]

def make_features(state, home, away, day, season, league, odds):
    p = 1 / np.array(odds, dtype=float)
    margin = p.sum() - 1
    p = p / p.sum()
    row = {"p_home": p[0], "p_draw": p[1], "p_away": p[2], "abs_gap": abs(p[0] - p[2]),
           "margin": margin, "month": day.month, "weekday": day.dayofweek, "leagueID": league}

    for side, team in (("home", home), ("away", away)):
        s = state.get(team)
        last = s["last_day"] if s else None
        row[f"{side}_rest"] = min((day - last).days, 14) if last is not None else np.nan
        stale = s is None or season - s["season"] > 1
        recent = [] if stale else list(s["recent"])
        row[f"{side}_elo"] = NEW if stale else s["elo"]
        means = np.mean(recent, axis=0) if recent else [np.nan] * 3
        for name, value in zip(["pts", "gf", "ga"], means):
            row[f"{side}_form_{name}"] = value
        row[f"{side}_n_prior"] = len(recent)

    row["rest_diff"] = row["home_rest"] - row["away_rest"]
    row["form_pts_diff"] = row["home_form_pts"] - row["away_form_pts"]
    row["elo_diff"] = row["home_elo"] - row["away_elo"]
    row["elo_exp_home"] = 1 / (1 + 10 ** (-(row["elo_diff"] + HOME_ADV) / 400))
    return pd.DataFrame([row])[full]

st.title("Football match outcome predictor")
st.caption("Learning demo. Team history ends in May 2021. Not betting advice.")
league = st.selectbox("League", list(B["league_names"]), format_func=B["league_names"].get)
names = sorted(n for n, t in B["ids"].items()
               if t in B["state"] and B["state"][t]["league"] == league
               and B["state"][t]["season"] == B["last_season"])
home = st.selectbox("Home team", names)
away = st.selectbox("Away team", names, index=1)
day = st.date_input("Match date", value=date(2021, 8, 14), min_value=B["first_date"])
c1, c2, c3 = st.columns(3)
oh = c1.number_input("Home odds", min_value=1.01, value=2.60)
od = c2.number_input("Draw odds", min_value=1.01, value=3.40)
oa = c3.number_input("Away odds", min_value=1.01, value=2.70)

if st.button("Predict"):
    if home == away:
        st.error("Pick two different teams")
    else:
        row = make_features(B["state"], B["ids"][home], B["ids"][away], pd.Timestamp(day),
                            B["last_season"] + 1, league, [oh, od, oa])
        p = B["model"].predict_proba(row)[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Home win", f"{p[2]:.1%}")
        m2.metric("Draw", f"{p[1]:.1%}")
        m3.metric("Away win", f"{p[0]:.1%}")
