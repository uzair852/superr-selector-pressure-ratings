"""
Step 2: Win-probability model and per-ball leverage (match pressure).

Input : outputs/ball_state.csv  (from 01_build_match_state.py)
Output: outputs/ball_leverage.csv

Method
1. For every ball, add how many balls the striker and non-striker have already faced
   (new vs set batters).
2. Train a win-probability (WP) model for each innings with 5-fold cross-validation grouped
   by match, so every ball is scored by a model that never saw that match.
   Monotonic constraints keep the model sensible (more wickets in hand never lowers WP, etc.).
3. For each ball, predict WP after each possible outcome (dot, 1, 2, 4, 6, wicket).
   Leverage = expected absolute change in WP, using how often each outcome happens in that phase.
   Leverage Index (LI) = leverage / average leverage, so an average ball = 1.0.
4. Knockout matches get a 1.25x boost. Super-over balls are set to the top LI value.
5. Balls in the top 20% of LI are labelled pressure balls (is_pressure = 1).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"

KNOCKOUT_BOOST = 1.25
PRESSURE_QUANTILE = 0.80
OUTCOMES = ["0", "1", "2", "4", "6", "W"]

# Features and monotonic direction (+1 = raises batting side's WP, -1 = lowers, 0 = free)
FEATS_INN1 = {"score_before": 1, "wkts_in_hand": 1, "balls_left": 1,
              "striker_balls": 0, "nonstriker_balls": 0, "is_ipl": 0}
FEATS_INN2 = {"runs_needed": -1, "wkts_in_hand": 1, "balls_left": 1, "rrr": -1,
              "striker_balls": 0, "nonstriker_balls": 0, "is_ipl": 0}


def add_batter_set_features(b):
    """Balls already faced in this innings by the current striker and non-striker."""
    b = b.sort_values(["match_id", "innings", "innings_ball_num"]).reset_index(drop=True)
    b["striker_balls"] = b.groupby(["match_id", "innings", "striker_id"])["ball_faced"].cumsum() - b["ball_faced"]

    # Non-striker: look up how many balls they had faced up to this point
    faced = b[["match_id", "innings", "innings_ball_num", "striker_id", "ball_faced"]].copy()
    faced["cum"] = faced.groupby(["match_id", "innings", "striker_id"])["ball_faced"].cumsum()
    faced = faced.rename(columns={"striker_id": "non_striker_id", "innings_ball_num": "ib"})
    left = b[["match_id", "innings", "innings_ball_num", "non_striker_id"]].reset_index()
    left = left.sort_values("innings_ball_num")
    faced = faced.sort_values("ib")
    merged = pd.merge_asof(left, faced[["match_id", "innings", "non_striker_id", "ib", "cum"]],
                           left_on="innings_ball_num", right_on="ib",
                           by=["match_id", "innings", "non_striker_id"],
                           allow_exact_matches=False, direction="backward")
    merged = merged.set_index("index").sort_index()
    b["nonstriker_balls"] = merged["cum"].fillna(0).astype(int).values
    return b


def add_outcome_label(b):
    """Did the batting team win? Ties / no results / super-over games are excluded from training."""
    has_so = b.groupby("match_id")["is_super_over"].transform("max") == 1
    b["train_ok"] = (b["win_team_id"].notna() & ~has_so & (b["innings"] <= 2)).astype(int)
    b["bat_won"] = (b["batting_team_id"] == b["win_team_id"]).astype(int)
    return b


def hypothetical_states(df, innings, outcome):
    """Match state right after this ball, if the ball produced `outcome` (always a legal ball)."""
    s = df.copy()
    s["balls_left"] = (s["balls_left"] - 1).clip(lower=0)
    if outcome == "W":
        s["wkts_in_hand"] = s["wkts_in_hand"] - 1
        s["striker_balls"] = 0
        r = 0
    else:
        r = int(outcome)
        s["striker_balls"] = s["striker_balls"] + 1
    if innings == 1:
        s["score_before"] = s["score_before"] + r
    else:
        s["runs_needed"] = s["runs_needed"] - r
        s["rrr"] = np.where(s["balls_left"] > 0, s["runs_needed"] * 6 / s["balls_left"].clip(lower=1), 36.0)
    return s


def terminal_override(state, wp, innings):
    """Force WP to 0/1 when the chase is already decided."""
    if innings != 2:
        return np.where(state["wkts_in_hand"] <= 0, np.minimum(wp, wp), wp)
    won = state["runs_needed"] <= 0
    lost = (~won) & ((state["wkts_in_hand"] <= 0) | (state["balls_left"] <= 0))
    return np.where(won, 1.0, np.where(lost, 0.0, wp))


def outcome_probs(b):
    """How often each outcome happens, by phase (legal balls only)."""
    legal = b[(b["is_legal"] == 1) & (b["innings"] <= 2)].copy()
    legal["outcome"] = np.where(legal["team_wicket"] == 1, "W",
                                legal["runs"].clip(upper=6).astype(str))
    legal.loc[legal["outcome"].isin(["3", "5"]), "outcome"] = "2"
    p = pd.crosstab(legal["phase"], legal["outcome"], normalize="index")
    return p.reindex(columns=OUTCOMES, fill_value=0)


def fit_and_score(b, innings, feats, probs):
    df = b[b["innings"] == innings].copy()
    if innings == 2:
        df = df[df["runs_needed"] > 0]
        df["rrr"] = df["rrr"].clip(upper=36)
    X_cols = list(feats.keys())
    mono = list(feats.values())

    df["wp"] = np.nan
    for o in OUTCOMES:
        df[f"wp_{o}"] = np.nan

    gkf = GroupKFold(n_splits=5)
    for tr_idx, te_idx in gkf.split(df, groups=df["match_id"]):
        tr = df.iloc[tr_idx]
        tr = tr[tr["train_ok"] == 1]
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4,
                                               min_samples_leaf=200, l2_regularization=1.0,
                                               monotonic_cst=mono, random_state=42)
        model.fit(tr[X_cols], tr["bat_won"])
        te = df.iloc[te_idx]
        df.iloc[te_idx, df.columns.get_loc("wp")] = model.predict_proba(te[X_cols])[:, 1]
        for o in OUTCOMES:
            st = hypothetical_states(te, innings, o)
            wp_o = model.predict_proba(st[X_cols])[:, 1]
            df.iloc[te_idx, df.columns.get_loc(f"wp_{o}")] = terminal_override(st, wp_o, innings)

    # Expected absolute swing in WP for this ball
    p = probs.reindex(df["phase"].replace("super_over", "death")).values
    swings = np.column_stack([np.abs(df[f"wp_{o}"] - df["wp"]) for o in OUTCOMES])
    df["leverage"] = (p * swings).sum(axis=1)
    df["wp_swing_boundary_vs_wicket"] = df["wp_4"] - df["wp_W"]

    ev = df[df["train_ok"] == 1]
    print(f"Innings {innings}: balls={len(ev):,}  AUC={roc_auc_score(ev['bat_won'], ev['wp']):.3f}  "
          f"Brier={brier_score_loss(ev['bat_won'], ev['wp']):.3f}  LogLoss={log_loss(ev['bat_won'], ev['wp']):.3f}")
    keep = ["wp", "leverage", "wp_swing_boundary_vs_wicket"] + [f"wp_{o}" for o in OUTCOMES]
    return df[keep]


def main():
    b = pd.read_csv(OUT / "ball_state.csv", low_memory=False)
    b = add_batter_set_features(b)
    b = add_outcome_label(b)
    probs = outcome_probs(b)
    print("Outcome probabilities by phase:\n", probs.round(3), "\n")

    res1 = fit_and_score(b, 1, FEATS_INN1, probs)
    res2 = fit_and_score(b, 2, FEATS_INN2, probs)
    b = b.join(pd.concat([res1, res2]))

    # Balls after a chase is already won get zero leverage
    b["leverage"] = b["leverage"].fillna(0.0)
    reg = b["innings"] <= 2
    mean_lev = b.loc[reg, "leverage"].mean()
    b["li"] = b["leverage"] / mean_lev
    b.loc[b["knock_out"] == 1, "li"] *= KNOCKOUT_BOOST
    b.loc[b["is_super_over"] == 1, "li"] = b.loc[reg, "li"].max()

    threshold = b.loc[reg, "li"].quantile(PRESSURE_QUANTILE)
    b["is_pressure"] = ((b["li"] >= threshold) | (b["is_super_over"] == 1)).astype(int)
    print(f"\nPressure threshold LI >= {threshold:.2f}  |  pressure balls: {b['is_pressure'].sum():,} "
          f"({b['is_pressure'].mean():.1%})")

    print("\nShare of pressure balls by innings and phase:")
    print(b[reg].pivot_table(index="phase", columns="innings", values="is_pressure", aggfunc="mean").round(3))

    print("\nCalibration check, innings 2 (predicted WP vs actual win rate):")
    ev = b[(b["innings"] == 2) & (b["train_ok"] == 1) & b["wp"].notna()].copy()
    ev["bin"] = pd.cut(ev["wp"], np.linspace(0, 1, 11))
    print(ev.groupby("bin", observed=True).agg(pred=("wp", "mean"), actual=("bat_won", "mean"),
                                               n=("wp", "size")).round(3).to_string())

    print("\nNew vs set batters, same chase situation (needing 25-35 off 13-24 balls, 5-8 wkts in hand):")
    s = b[(b["innings"] == 2) & b["runs_needed"].between(25, 35) & b["balls_left"].between(13, 24)
          & b["wkts_in_hand"].between(5, 8)].copy()
    s["batters"] = np.where((s["striker_balls"] < 6) & (s["nonstriker_balls"] < 6), "both new",
                   np.where((s["striker_balls"] >= 15) & (s["nonstriker_balls"] >= 15), "both set", "mixed"))
    print(s.groupby("batters").agg(mean_wp=("wp", "mean"), mean_li=("li", "mean"), n=("li", "size")).round(3))

    print("\nExample: highest-leverage regular balls")
    cols = ["match_id", "innings", "overid", "over_ball_num", "score_before", "wkts_in_hand",
            "balls_left", "runs_needed", "wp", "li"]
    print(b[reg].nlargest(8, "li")[cols].round(3).to_string(index=False))

    b.to_csv(OUT / "ball_leverage.csv", index=False)
    print(f"\nSaved {OUT / 'ball_leverage.csv'}")


if __name__ == "__main__":
    main()
