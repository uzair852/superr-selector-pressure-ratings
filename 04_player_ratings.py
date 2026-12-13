"""
Step 4: Player ratings under pressure.

Input : outputs/ball_pressure.csv  (from 03_personal_pressure.py)
Output: outputs/ball_values.csv       (per-ball value for every batter and bowler; used by script 5)
        outputs/batting_ratings.csv   (one row per batter)
        outputs/bowling_ratings.csv   (one row per bowler)

How a ball is valued (in runs, positive = good for the player)
  Batter : (runs scored - expected runs) - WICKET_COST x (dismissed - expected dismissal chance)
  Bowler : (expected runs - runs conceded) + WICKET_COST x (wicket value - expected wicket value)

"Expected" comes from models trained on every other match (5-fold, grouped by match). They know the
situation: innings, over, wickets in hand, pitch factor, required rate, leverage, the pressure
situations from script 3, how set the batter is, competition level, and OPPONENT QUALITY.

Opponent quality (uses only matches played BEFORE the current one)
  For each batter and bowler: runs per ball vs the phase average in his last 4 matches (form) and
  in everything older (record). Both are shrunk towards zero for small samples and given to the
  expected-value models, which learn how much weight each deserves.

Wicket value
  A wicket is worth more when the dismissed batter was expected to score more from that point than
  a typical batter would at the same stage of the innings.
  Model A predicts a batter's remaining runs from who he is and how set he is (balls faced, runs,
  batting position, wickets in hand, his own quality) plus the match stage. Model B predicts it from
  the match stage alone (balls left, pitch). Wicket value = A / B, limited to 0.25-3.0.
  Set batter = more than 1, tail-ender = less than 1.

Ratings (runs per 100 balls vs expectation; dead-game balls are excluded everywhere)
  raw_pressure    : average value on HIGH-pressure balls
  raw_live        : average value on all live balls (high + normal)
  skill           : raw_live shrunk towards the league average      = raw_live x n_live / (n_live + K_SKILL)
  pressure_rating : raw_pressure shrunk towards the player's own skill
                    = skill + (raw_pressure - skill) x n_pressure / (n_pressure + K_PRESSURE)
  normal_rating   : the same calculation on NORMAL balls (his usual level)
  clutch_lift     : pressure_rating - normal_rating
  consistency     : share of his matches with a positive total value on pressure balls (descriptive only)

The shrinkage constants were tuned on held-out data: ratings built from half of each player's
matches were scored on how well they predict his pressure performance in the other half.
The script prints that validation. Players are ranked by pressure_rating.
Eligibility: at least MIN_PRESSURE_BALLS pressure balls across MIN_MATCHES matches.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"

WICKET_COST = {"powerplay": 9.3, "middle": 5.1, "death": 2.5, "super_over": 2.5}   # runs, from expected innings totals
LI_WEIGHT_MIN, LI_WEIGHT_MAX = 1.0, 5.0           # only used for the leverage-weighted sensitivity check
RECENT_MATCHES = 4
SHRINK_RECENT, SHRINK_OLDER = 30, 100          # balls
MIN_PRESSURE_BALLS, MIN_MATCHES = 150, 15
MIN_BALLS_IN_MATCH = 5                         # pressure balls needed for a match to count for consistency
# Shrinkage constants in balls (chosen by the held-out validation printed by this script)
K = {"bat": {"skill": 1600, "pressure": 400}, "bowl": {"skill": 800, "pressure": 1600}}
K_GRID_SKILL = [100, 200, 400, 800, 1600]
K_GRID_PRESSURE = [100, 200, 400, 800, 1600, 1e9]

# Full-member / IPL sides. Everyone else (associates, A teams) is a lower tier of opposition.
TOP_TEAMS = {1, 2, 3, 4, 5, 7, 8, 242, 3508, 3509, 17, 18, 19, 20, 21, 22, 25, 27, 28, 78}

BAT_FLAGS = ["collapse", "dot_squeeze", "tail_shepherd", "chase_squeeze", "hot_bowler"]
BOWL_FLAGS = ["over_hit", "spell_hit", "after_boundary", "big_partnership", "set_batter"]
CONTEXT = ["inn", "legal_feat", "wkts_in_hand", "pitch_factor", "is_ipl", "knock_out",
           "rrr_feat", "runs_needed", "li", "is_pressure"]


# ---------------------------------------------------------------- preparation
def prepare(b):
    b = b.sort_values(["match_id", "innings", "innings_ball_num"]).reset_index(drop=True)
    b["match_date"] = pd.to_datetime(b["match_date"])
    so = b["is_super_over"] == 1
    # Super-over balls are described to the models as final-over balls of a normal innings
    b["inn"] = np.where(b["innings"].isin([1, 3]), 1, 2)
    b["legal_feat"] = np.where(so, 114 + b["legal_before"], b["legal_before"])
    b["rrr_feat"] = b["rrr"].clip(upper=36)
    b["bat_team_top"] = b["batting_team_id"].isin(TOP_TEAMS).astype(int)
    b["bowl_team_top"] = b["bowling_team_id"].isin(TOP_TEAMS).astype(int)
    b["striker_out"] = ((b["team_wicket"] == 1) & (b["dismissed_player_id"] == b["striker_id"])).astype(int)
    b["wkt_cost"] = b["phase"].map(WICKET_COST)
    b["phase_m"] = b["phase"].replace("super_over", "death")
    return b


def add_prior_quality(b):
    """Each player's form (last 4 matches) and older record, using only earlier matches."""
    reg = b[b["is_super_over"] == 0]

    def build(df, pid, val, prefix):
        df = df.assign(exp=df.groupby("phase")[val].transform("mean"))
        m = (df.groupby([pid, "match_id", "match_date"], as_index=False)
               .agg(d=(val, "sum"), e=("exp", "sum"), n=(val, "size")))
        m["d"] = m["d"] - m["e"]
        m = m.sort_values([pid, "match_date", "match_id"])
        g = m.groupby(pid)
        cum_d = g["d"].cumsum() - m["d"]
        cum_n = g["n"].cumsum() - m["n"]
        rec_d = g["d"].transform(lambda x: x.shift(1).rolling(RECENT_MATCHES, min_periods=1).sum()).fillna(0)
        rec_n = g["n"].transform(lambda x: x.shift(1).rolling(RECENT_MATCHES, min_periods=1).sum()).fillna(0)
        m[f"{prefix}_recent"] = rec_d / (rec_n + SHRINK_RECENT)
        m[f"{prefix}_older"] = (cum_d - rec_d) / ((cum_n - rec_n) + SHRINK_OLDER)
        m[f"{prefix}_prior_balls"] = cum_n
        return m[[pid, "match_id", f"{prefix}_recent", f"{prefix}_older", f"{prefix}_prior_balls"]]

    bowl_q = build(reg, "bowler_id", "bowler_runs", "bowlq")
    bat_q = build(reg[reg["ball_faced"] == 1], "striker_id", "runs", "batq")
    b = b.merge(bowl_q, on=["bowler_id", "match_id"], how="left").merge(bat_q, on=["striker_id", "match_id"], how="left")
    for c in ["bowlq_recent", "bowlq_older", "bowlq_prior_balls", "batq_recent", "batq_older", "batq_prior_balls"]:
        b[c] = b[c].fillna(0)
    return b


def report_form_weights(b):
    """Simple check for the report: how much do form and older record predict this match?"""
    def fit(pid, val, rq, oq, label):
        df = b[b["is_super_over"] == 0]
        if val == "runs":
            df = df[df["ball_faced"] == 1]
        df = df.assign(exp=df.groupby("phase")[val].transform("mean"))
        m = df.groupby([pid, "match_id"]).agg(d=(val, "sum"), e=("exp", "sum"), n=(val, "size"),
                                              r=(rq, "first"), o=(oq, "first")).reset_index()
        m = m[m["n"] >= 10]
        y = (m["d"] - m["e"]) / m["n"]
        A = np.column_stack([np.ones(len(m)), m["r"], m["o"]]) * np.sqrt(m["n"].values)[:, None]
        coef = np.linalg.lstsq(A, y * np.sqrt(m["n"]), rcond=None)[0]
        print(f"  {label}: weight on form (last {RECENT_MATCHES}) = {coef[1]:.2f}, weight on older record = {coef[2]:.2f}")
    print("Opponent quality check (both shrunk, earlier matches only):")
    fit("bowler_id", "bowler_runs", "bowlq_recent", "bowlq_older", "Bowlers")
    fit("striker_id", "runs", "batq_recent", "batq_older", "Batters")


# ---------------------------------------------------------------- models
def cv_predict(df, feats, target, kind):
    """Out-of-fold predictions: each match is predicted by a model that never saw it."""
    pred = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=5).split(df, groups=df["match_id"]):
        if kind == "clf":
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=4,
                                               min_samples_leaf=150, l2_regularization=1.0, random_state=42)
            m.fit(df.iloc[tr][feats], df.iloc[tr][target])
            pred[te] = m.predict_proba(df.iloc[te][feats])[:, 1]
        else:
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=4,
                                              min_samples_leaf=150, l2_regularization=1.0, random_state=42)
            m.fit(df.iloc[tr][feats], df.iloc[tr][target])
            pred[te] = m.predict(df.iloc[te][feats])
    return pred


def add_wicket_value(b):
    """Value of dismissing the current striker, from his expected remaining runs in the innings."""
    tot = b.groupby(["match_id", "innings", "striker_id"])["runs"].transform("sum")
    b["striker_remaining"] = tot - b["striker_runs"]
    stage = ["balls_left", "pitch_factor", "inn"]
    who = ["striker_balls", "striker_runs", "batting_order", "wkts_in_hand", "batq_recent", "batq_older",
           "is_ipl", "bat_team_top"]
    b["x_remaining"] = np.clip(cv_predict(b, stage + who, "striker_remaining", "reg"), 0.5, None)
    b["x_remaining_stage"] = np.clip(cv_predict(b, stage, "striker_remaining", "reg"), 0.5, None)
    ratio = b["x_remaining"] / b["x_remaining_stage"]
    ratio = ratio / ratio[b["bowler_wicket"] == 1].mean()          # average wicket = 1.0
    b["wicket_value"] = ratio.clip(0.25, 3.0)
    b["wkt_w"] = b["bowler_wicket"] * b["wicket_value"]
    return b


def add_ball_values(b):
    bat_feats = CONTEXT + BAT_FLAGS + ["striker_balls", "bowlq_recent", "bowlq_older", "bowl_team_top"]
    bowl_feats = CONTEXT + BOWL_FLAGS + ["striker_balls", "striker_sr", "partnership_runs", "batting_order",
                                         "batq_recent", "batq_older", "bat_team_top"]
    faced = b[b["ball_faced"] == 1].copy()
    faced["x_runs_bat"] = cv_predict(faced, bat_feats, "runs", "reg")
    faced["x_out"] = cv_predict(faced, bat_feats, "striker_out", "clf")
    b = b.join(faced[["x_runs_bat", "x_out"]])
    b["bat_value"] = (b["runs"] - b["x_runs_bat"]) - b["wkt_cost"] * (b["striker_out"] - b["x_out"])

    b["x_runs_bowl"] = cv_predict(b, bowl_feats, "bowler_runs", "reg")
    b["x_wkt_w"] = cv_predict(b, bowl_feats, "wkt_w", "reg")
    b["bowl_value"] = (b["x_runs_bowl"] - b["bowler_runs"]) + b["wkt_cost"] * (b["wkt_w"] - b["x_wkt_w"])
    b["li_weight"] = b["li"].clip(LI_WEIGHT_MIN, LI_WEIGHT_MAX)
    return b


# ---------------------------------------------------------------- aggregation
def two_stage(raw_live, n_live, raw_part, n_part, k_skill, k_part):
    skill = raw_live * n_live / (n_live + k_skill)
    return skill, skill + (raw_part - skill) * n_part / (n_part + k_part)


def validate_shrinkage(d, eligible_ids, role):
    """Build ratings from half of each player's matches and test them on the other half."""
    d = d[d["player_id"].isin(eligible_ids)].copy()
    d["half"] = d.groupby("player_id")["match_id"].transform(lambda x: x.rank(method="dense") % 2).astype(int)
    d["hi"] = (d["tier"] == "high").astype(int)
    d["v_hi"] = d["v"].where(d["hi"] == 1)
    t = d.groupby(["player_id", "half"]).agg(live=("v", "mean"), n_live=("v", "size"),
                                             press=("v_hi", "mean"), n_press=("hi", "sum")).reset_index()
    a, c = t[t["half"] == 0].set_index("player_id"), t[t["half"] == 1].set_index("player_id")
    idx = a.index.intersection(c.index)
    X = pd.concat([a.loc[idx], c.loc[idx]])
    Y = pd.concat([c.loc[idx], a.loc[idx]])["press"].values
    rows = []
    for ks in K_GRID_SKILL:
        for kp in K_GRID_PRESSURE:
            _, est = two_stage(X["live"], X["n_live"], X["press"], X["n_press"], ks, kp)
            rows.append((ks, kp, np.corrcoef(est, Y)[0, 1], np.sqrt(np.mean((est - Y) ** 2)) * 100))
    g = pd.DataFrame(rows, columns=["k_skill", "k_pressure", "corr", "rmse"]).sort_values("rmse")
    raw_rmse = np.sqrt(np.mean((X["press"].values - Y) ** 2)) * 100
    raw_corr = np.corrcoef(X["press"], Y)[0, 1]
    live_corr = np.corrcoef(X["live"], Y)[0, 1]
    _, est = two_stage(X["live"], X["n_live"], X["press"], X["n_press"], K[role]["skill"], K[role]["pressure"])
    print(f"  Held-out check on {len(idx)} eligible players (predicting pressure performance in unseen matches):")
    print(f"    raw pressure average   : corr {raw_corr:.2f}, error {raw_rmse:.1f} runs per 100 balls")
    print(f"    raw live-ball average  : corr {live_corr:.2f}")
    print(f"    our rating (k={K[role]['skill']}, {K[role]['pressure']}) : corr {np.corrcoef(est, Y)[0, 1]:.2f}, "
          f"error {np.sqrt(np.mean((est - Y) ** 2)) * 100:.1f}")
    print("    best five settings in the grid (k_pressure 1e9 = ignore pressure-specific results):")
    print("    " + g.head(5).round(3).to_string(index=False).replace("\n", "\n    "))


def rate(b, pid, name_col, value_col, tier_col, role):
    d = b[b[value_col].notna() & (b[tier_col] != "low")].copy()
    d = d.rename(columns={pid: "player_id", name_col: "player_name", tier_col: "tier"})
    d["v"] = d[value_col]
    hi = d[d["tier"] == "high"]
    no = d[d["tier"] == "normal"]

    r = d.groupby("player_id").agg(live_balls=("v", "size"), raw_live=("v", "mean")).reset_index()
    p = hi.groupby("player_id").agg(pressure_balls=("v", "size"), raw_pressure=("v", "mean"),
                                    pressure_matches=("match_id", "nunique"), avg_li=("li", "mean"),
                                    ipl_share=("is_ipl", "mean")).reset_index()
    lw = hi.assign(wv=hi["v"] * hi["li_weight"]).groupby("player_id").agg(a=("wv", "sum"), w=("li_weight", "sum"))
    p = p.merge((lw["a"] / lw["w"]).rename("raw_pressure_li_weighted").reset_index(), on="player_id")
    n = no.groupby("player_id").agg(normal_balls=("v", "size"), raw_normal=("v", "mean")).reset_index()
    r = r.merge(p, on="player_id", how="inner").merge(n, on="player_id", how="left")
    r[["normal_balls", "raw_normal"]] = r[["normal_balls", "raw_normal"]].fillna(0)

    ks, kp = K[role]["skill"], K[role]["pressure"]
    r["skill"], r["pressure_rating"] = two_stage(r["raw_live"], r["live_balls"], r["raw_pressure"], r["pressure_balls"], ks, kp)
    _, r["normal_rating"] = two_stage(r["raw_live"], r["live_balls"], r["raw_normal"], r["normal_balls"], ks, kp)
    r["clutch_lift"] = r["pressure_rating"] - r["normal_rating"]

    # Consistency (descriptive): share of matches with a positive total on pressure balls
    pm = hi.groupby(["player_id", "match_id"]).agg(n=("v", "size"), tot=("v", "sum")).reset_index()
    pm = pm[pm["n"] >= MIN_BALLS_IN_MATCH]
    pm["pos"] = (pm["tot"] > 0).astype(int)
    c = pm.groupby("player_id").agg(cons_matches=("pos", "size"), consistency=("pos", "mean")).reset_index()
    r = r.merge(c, on="player_id", how="left")

    last = d.sort_values("match_date").groupby("player_id").agg(player_name=("player_name", "last")).reset_index()
    r = r.merge(last, on="player_id")
    if role == "bat":
        s = hi.groupby("player_id").agg(runs=("runs", "sum"), outs=("striker_out", "sum"), nb=("v", "size")).reset_index()
        s["pressure_sr"] = 100 * s["runs"] / s["nb"]
        s["pressure_avg"] = s["runs"] / s["outs"].clip(lower=1)
        s = s.drop(columns=["runs", "nb"])
    else:
        s = hi.groupby("player_id").agg(runs=("bowler_runs", "sum"), legal=("is_legal", "sum"),
                                        wkts=("bowler_wicket", "sum"), wkt_value=("wkt_w", "sum")).reset_index()
        s["pressure_econ"] = 6 * s["runs"] / s["legal"].clip(lower=1)
        s["avg_wicket_value"] = s["wkt_value"] / s["wkts"].clip(lower=1)
        s = s.drop(columns=["runs", "legal", "wkt_value"])
    r = r.merge(s, on="player_id", how="left")

    for c_ in ["raw_live", "raw_pressure", "raw_pressure_li_weighted", "raw_normal", "skill",
               "pressure_rating", "normal_rating", "clutch_lift"]:
        r[c_] = 100 * r[c_]                                   # per 100 balls

    r["eligible"] = ((r["pressure_balls"] >= MIN_PRESSURE_BALLS) & (r["pressure_matches"] >= MIN_MATCHES)).astype(int)
    r = r.sort_values(["eligible", "pressure_rating"], ascending=False).reset_index(drop=True)
    r["rank"] = np.where(r["eligible"] == 1, np.arange(1, len(r) + 1), np.nan)
    print(f"\n{role.upper()}: players with pressure balls = {len(r)}, eligible = {r['eligible'].sum()}")
    validate_shrinkage(d, r.loc[r["eligible"] == 1, "player_id"], role)
    return r


def main():
    b = pd.read_csv(OUT / "ball_pressure.csv", low_memory=False)
    b = prepare(b)
    b = add_prior_quality(b)
    report_form_weights(b)
    b = add_wicket_value(b.copy())

    w = b[b["bowler_wicket"] == 1].copy()
    w["dismissed"] = np.where(w["batting_order"] >= 8, "tail (8-11)",
                     np.where(w["set_batter"] == 1, "set batter",
                     np.where(w["striker_balls"] < 6, "new top-7 batter", "other top-7 batter")))
    print("\nAverage wicket value by who was dismissed (1.0 = average wicket):")
    print(w.groupby("dismissed")["wicket_value"].agg(["size", "mean"]).round(2).to_string())
    top7 = w[w["batting_order"] <= 7].copy()
    top7["batter_quality"] = pd.qcut(top7["batq_older"], 4, labels=["weakest quarter", "below average", "above average", "strongest quarter"])
    print("\nAverage wicket value by the dismissed top-7 batter's record before the match:")
    print(top7.groupby("batter_quality", observed=True)["wicket_value"].agg(["size", "mean"]).round(2).to_string())

    b = add_ball_values(b.copy())

    bat = rate(b[b["ball_faced"] == 1], "striker_id", "striker_name", "bat_value", "bat_tier", "bat")
    bowl = rate(b, "bowler_id", "bowler_name", "bowl_value", "bowl_tier", "bowl")

    pd.set_option("display.width", 250)
    cols_b = ["rank", "player_name", "pressure_rating", "normal_rating", "clutch_lift", "raw_pressure", "consistency",
              "pressure_balls", "pressure_matches", "pressure_sr", "pressure_avg", "ipl_share"]
    cols_w = ["rank", "player_name", "pressure_rating", "normal_rating", "clutch_lift", "raw_pressure", "consistency",
              "pressure_balls", "pressure_matches", "pressure_econ", "wkts", "avg_wicket_value", "ipl_share"]
    print("\nTOP 15 BATTERS UNDER PRESSURE (ratings are runs added per 100 balls vs expectation)")
    print(bat[cols_b].head(15).round(2).to_string(index=False))
    print("\nTOP 15 BOWLERS UNDER PRESSURE (ratings are runs saved per 100 balls vs expectation)")
    print(bowl[cols_w].head(15).round(2).to_string(index=False))

    keep = ["match_id", "match_date", "innings", "innings_ball_num", "phase", "is_ipl", "striker_id", "striker_name",
            "bowler_id", "bowler_name", "ball_faced", "is_legal", "runs", "bowler_runs", "bowler_wicket", "striker_out",
            "li", "li_weight", "is_pressure", "bat_tier", "bowl_tier", "bat_value", "bowl_value", "wicket_value",
            "wkt_w", "wkt_cost", "x_runs_bat", "x_out", "x_runs_bowl", "x_wkt_w", "bat_team_top", "bowl_team_top"]
    b[keep].to_csv(OUT / "ball_values.csv", index=False)
    bat.to_csv(OUT / "batting_ratings.csv", index=False)
    bowl.to_csv(OUT / "bowling_ratings.csv", index=False)
    print(f"\nSaved ball_values.csv, batting_ratings.csv, bowling_ratings.csv in {OUT}")


if __name__ == "__main__":
    main()
