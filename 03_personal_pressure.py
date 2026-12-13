"""
Step 3: Personal-pressure layer, low-pressure (dead game) layer, and combined pressure flags.

Input : outputs/ball_leverage.csv  (from 02_win_prob_leverage.py)
Output: outputs/ball_pressure.csv

All situations are defined ONLY from what happened BEFORE the ball. Every ball in a situation is
then measured, good or bad, so successes are never cherry-picked.

Live match (applies to chases)
- live_chase : batting side's win probability is between LIVE_LOW and LIVE_HIGH (10%-90%).
               Personal-pressure flags in a chase only count when the chase is live.
- dead_game  : chase with win probability outside that range. Labelled LOW pressure, so
               runs or wickets in decided games ("stat padding") do not inflate a player's baseline.
  (First-innings WP is too uncertain to call a game dead: 98% of first-innings balls are 7%-90%.)

BATTER situations
- collapse      : arrived with 3+ wickets down in the previous 30 legal balls.
                  1st innings: only if he arrived before over 16 (late wickets while slogging are normal).
                  Chase: any over, but the chase must be live at his arrival. Applies to his whole innings.
- dot_squeeze   : his last 3 balls faced were all dots. Applies to the next ball.
- tail_shepherd : a top-7 batter with 3 or fewer wickets left, so he must score while protecting the tail.
- chase_squeeze : live chase, required rate at least 3 above the current run rate, from over 7 onwards.
- hot_bowler    : facing a bowler who is on top in THIS match: 12+ legal balls already bowled and
                  either 2+ wickets at no worse than the match scoring rate, or an economy of
                  0.7 x the match scoring rate or better. (Mirror of the bowler's set_batter.)

BOWLER situations
- over_hit         : conceded (10 x pitch_factor)+ runs off his first 2-5 legal balls of this over.
                     Rest of that over only. A new over always starts fresh.
- spell_hit        : 2+ earlier overs in this match at (10.5 x pitch_factor)+ per over.
                     All his later overs (comeback overs).
- after_boundary   : his previous ball IN THIS OVER went for 4 or 6, on a below-average scoring
                     pitch (pitch_factor < 1). Applies to the next ball. Never carries into a new over.
- big_partnership  : the current partnership is worth 50+ runs and needs breaking.
- set_batter       : facing a batter who has faced 20+ balls at a strike rate of (150 x pitch_factor)+.

Pitch factor (scoring conditions of THIS match, known before the ball)
- pitch_factor = this match's runs per ball so far / league runs per ball, where "so far" covers
  every ball of the match before this one (the whole first innings counts during the chase).
  It is blended with 60 balls at the league rate, so it starts at 1.0 and moves as evidence builds.
  1.0 = average pitch, 0.85 = low-scoring, 1.2 = high-scoring.

Combined flags
- bat_pressure  = match pressure (is_pressure) OR any batter situation
- bowl_pressure = match pressure (is_pressure) OR any bowler situation
- dead-game balls are never pressure balls (super-over balls always are)
- pressure_tier = 'high' (pressure), 'low' (dead game), 'normal' (everything else), per role
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"

LIVE_LOW, LIVE_HIGH = 0.10, 0.90
OVER_HIT_RUNS = 10                      # on an average pitch; scaled by pitch_factor
PITCH_PRIOR_BALLS = 60
AFTER_BOUNDARY_MAX_PITCH = 1.0
SPELL_MIN_OVERS, SPELL_ECON = 2, 10.5
COLLAPSE_WKTS, COLLAPSE_WINDOW = 3, 30
COLLAPSE_BEFORE_BALL_INN1 = 90          # first innings: arrival before over 16
DOT_RUN = 3
TAIL_WKTS_IN_HAND, TOP_ORDER = 3, 7
SQUEEZE_GAP, SQUEEZE_FROM_BALL = 3.0, 36
PARTNERSHIP_RUNS = 50
SET_BALLS, SET_SR = 20, 150

HOT_MIN_BALLS, HOT_WKTS, HOT_ECON_RATIO = 12, 2, 0.70

BAT_FLAGS = ["collapse", "dot_squeeze", "tail_shepherd", "chase_squeeze", "hot_bowler"]
BOWL_FLAGS = ["over_hit", "spell_hit", "after_boundary", "big_partnership", "set_batter"]


# ---------------------------------------------------------------- live / dead game
def add_live_flags(b):
    chase = b["innings"] == 2
    wp = b["wp"]
    b["live_chase"] = (chase & wp.between(LIVE_LOW, LIVE_HIGH)).astype(int)
    # Chase already won (wp is NaN after target reached) or outside the live window
    b["dead_game"] = (chase & ((wp < LIVE_LOW) | (wp > LIVE_HIGH) | wp.isna())).astype(int)
    b["live_ok"] = ((b["innings"] == 1) | (b["live_chase"] == 1)).astype(int)
    return b


# ---------------------------------------------------------------- pitch / scoring conditions
def add_pitch_factor(b):
    """Scoring rate of this match so far (all balls before this one) relative to the league."""
    reg = b["is_super_over"] == 0
    league_rpb = b.loc[reg, "total_runs"].sum() / b.loc[reg, "is_legal"].sum()
    runs = b["total_runs"].where(reg, 0)
    legal = b["is_legal"].where(reg, 0)
    cum_runs = runs.groupby(b["match_id"]).cumsum() - runs
    cum_legal = legal.groupby(b["match_id"]).cumsum() - legal
    b["match_rpb_before"] = (PITCH_PRIOR_BALLS * league_rpb + cum_runs) / (PITCH_PRIOR_BALLS + cum_legal)
    b["pitch_factor"] = b["match_rpb_before"] / league_rpb
    return b


# ---------------------------------------------------------------- shared running stats
def add_running_stats(b):
    # Current partnership runs
    start = (b.groupby(["match_id", "innings", "wkts_before"])["score_before"].transform("min"))
    b["partnership_runs"] = b["score_before"] - start

    # Striker's runs so far in this innings (strike_balls already from script 2)
    b["striker_runs"] = b.groupby(["match_id", "innings", "striker_id"])["runs"].cumsum() - b["runs"]
    with np.errstate(divide="ignore", invalid="ignore"):
        b["striker_sr"] = np.where(b["striker_balls"] > 0, 100 * b["striker_runs"] / b["striker_balls"], 0)
    return b


# ---------------------------------------------------------------- bowler situations
def bowler_over_hit(b):
    g = b.groupby(["match_id", "innings", "overid", "bowler_id"])
    ov_runs = g["bowler_runs"].cumsum() - b["bowler_runs"]
    ov_legal = g["is_legal"].cumsum() - b["is_legal"]
    b["over_runs_before"] = ov_runs
    b["over_hit"] = (ov_legal.between(2, 5) & (ov_runs >= OVER_HIT_RUNS * b["pitch_factor"])).astype(int)
    # shift(1) is within the over, so the first ball of a new over is never "after a boundary"
    b["after_boundary"] = ((g["is_boundary"].shift(1).fillna(0) == 1) &
                           (b["pitch_factor"] < AFTER_BOUNDARY_MAX_PITCH)).astype(int)
    return b


def bowler_spell_hit(b):
    ov = (b.groupby(["match_id", "innings", "overid", "bowler_id"], as_index=False)
            .agg(r=("bowler_runs", "sum"), pf=("pitch_factor", "first"))
            .sort_values(["match_id", "innings", "overid"]))
    grp = ov.groupby(["match_id", "bowler_id"])
    ov["prior_overs"] = grp.cumcount()
    ov["prior_runs"] = grp["r"].cumsum() - ov["r"]
    ov["spell_hit"] = ((ov["prior_overs"] >= SPELL_MIN_OVERS) &
                       (ov["prior_runs"] / ov["prior_overs"].clip(lower=1) >= SPELL_ECON * ov["pf"])).astype(int)
    return b.merge(ov[["match_id", "innings", "overid", "bowler_id", "prior_overs", "prior_runs", "spell_hit"]],
                   on=["match_id", "innings", "overid", "bowler_id"], how="left")


def bowler_partnership_and_set(b):
    b["big_partnership"] = (b["partnership_runs"] >= PARTNERSHIP_RUNS).astype(int)
    b["set_batter"] = ((b["striker_balls"] >= SET_BALLS) & (b["striker_sr"] >= SET_SR * b["pitch_factor"])).astype(int)
    return b


# ---------------------------------------------------------------- batter situations
def batter_collapse(b):
    first_at_legal = (b.groupby(["match_id", "innings", "legal_before"], as_index=False)["wkts_before"].min()
                        .rename(columns={"legal_before": "lag_legal", "wkts_before": "wkts_at_lag"}))
    b["lag_legal"] = (b["legal_before"] - COLLAPSE_WINDOW).clip(lower=0)
    b = b.merge(first_at_legal, on=["match_id", "innings", "lag_legal"], how="left")
    b["wkts_last30"] = b["wkts_before"] - b["wkts_at_lag"].fillna(0)

    cols = ["match_id", "innings", "innings_ball_num", "legal_before", "wkts_last30", "live_chase"]
    s = b[cols + ["striker_id"]].rename(columns={"striker_id": "player_id"})
    n = b[cols + ["non_striker_id"]].rename(columns={"non_striker_id": "player_id"})
    arr = (pd.concat([s, n]).sort_values("innings_ball_num")
             .drop_duplicates(["match_id", "innings", "player_id"], keep="first"))

    collapsed = arr["wkts_last30"] >= COLLAPSE_WKTS
    inn1_ok = (arr["innings"] == 1) & (arr["legal_before"] < COLLAPSE_BEFORE_BALL_INN1)
    inn2_ok = (arr["innings"] == 2) & (arr["live_chase"] == 1)
    arr["collapse"] = (collapsed & (inn1_ok | inn2_ok)).astype(int)
    arr = arr.rename(columns={"player_id": "striker_id", "wkts_last30": "wkts_last30_at_arrival"})

    b = b.merge(arr[["match_id", "innings", "striker_id", "collapse", "wkts_last30_at_arrival"]],
                on=["match_id", "innings", "striker_id"], how="left")
    b["collapse"] = b["collapse"].fillna(0).astype(int)
    return b.drop(columns=["lag_legal", "wkts_at_lag"])


def batter_dot_squeeze(b):
    faced = b[b["ball_faced"] == 1].copy()
    faced["dot_faced"] = (faced["runs"] == 0).astype(int)
    g = faced.groupby(["match_id", "innings", "striker_id"])["dot_faced"]
    faced["dots_last3"] = g.transform(lambda x: x.shift(1).rolling(DOT_RUN, min_periods=DOT_RUN).sum())
    faced["dot_squeeze"] = (faced["dots_last3"] == DOT_RUN).astype(int)
    b = b.join(faced["dot_squeeze"])
    b["dot_squeeze"] = b["dot_squeeze"].fillna(0).astype(int)
    return b


def batter_hot_bowler(b):
    """The bowler's figures in this match before this ball, compared with the match scoring rate."""
    g = b.groupby(["match_id", "innings", "bowler_id"])
    balls = g["is_legal"].cumsum() - b["is_legal"]
    runs = g["bowler_runs"].cumsum() - b["bowler_runs"]
    wkts = g["bowler_wicket"].cumsum() - b["bowler_wicket"]
    rpb = runs / balls.clip(lower=1)
    b["bowler_match_balls"], b["bowler_match_runs"], b["bowler_match_wkts"] = balls, runs, wkts
    b["hot_bowler"] = ((balls >= HOT_MIN_BALLS) &
                       (((wkts >= HOT_WKTS) & (rpb <= b["match_rpb_before"])) |
                        (rpb <= HOT_ECON_RATIO * b["match_rpb_before"]))).astype(int)
    return b


def batter_tail_and_squeeze(b):
    b["tail_shepherd"] = ((b["wkts_in_hand"] <= TAIL_WKTS_IN_HAND) &
                          (b["batting_order"] <= TOP_ORDER)).astype(int)
    b["chase_squeeze"] = ((b["innings"] == 2) & (b["legal_before"] >= SQUEEZE_FROM_BALL) &
                          ((b["rrr"] - b["crr"]) >= SQUEEZE_GAP)).astype(int)
    return b


# ---------------------------------------------------------------- reporting
def baseline_table(b, flag, who):
    """League outcomes in a situation vs NORMAL balls (not pressure, not dead) in the same phase."""
    r = b[b["is_super_over"] == 0]
    if who == "bowl":
        r = r.assign(runs_pb=r["bowler_runs"], wkt_pb=r["bowler_wicket"], tier=r["bowl_tier"])
    else:
        r = r[r["ball_faced"] == 1]
        r = r.assign(runs_pb=r["runs"], wkt_pb=r["team_wicket"], tier=r["bat_tier"])
    ctx = r[r[flag] == 1].groupby("phase").agg(n=("runs_pb", "size"), ctx_runs=("runs_pb", "mean"),
                                                 ctx_wkt=("wkt_pb", "mean"))
    base = r[r["tier"] == "normal"].groupby("phase").agg(normal_runs=("runs_pb", "mean"),
                                                          normal_wkt=("wkt_pb", "mean"))
    return ctx.join(base)[["n", "ctx_runs", "normal_runs", "ctx_wkt", "normal_wkt"]].round(3)


def main():
    b = pd.read_csv(OUT / "ball_leverage.csv", low_memory=False)
    b = b.sort_values(["match_id", "innings", "innings_ball_num"]).reset_index(drop=True)

    b = add_live_flags(b)
    b = add_pitch_factor(b)
    b = add_running_stats(b)
    b = bowler_over_hit(b)
    b = bowler_spell_hit(b)
    b = bowler_partnership_and_set(b)
    b = batter_collapse(b)
    b = b.sort_values(["match_id", "innings", "innings_ball_num"]).reset_index(drop=True)
    b = batter_dot_squeeze(b)
    b = batter_tail_and_squeeze(b)
    b = batter_hot_bowler(b)

    # Personal situations only count in a live match, and never in super overs (already max pressure)
    for c in BAT_FLAGS + BOWL_FLAGS:
        b[c] = ((b[c] == 1) & (b["live_ok"] == 1) & (b["is_super_over"] == 0)).astype(int)

    so = b["is_super_over"] == 1
    dead = b["dead_game"] == 1
    bat_any = b[BAT_FLAGS].max(axis=1) == 1
    bowl_any = b[BOWL_FLAGS].max(axis=1) == 1
    b["bat_pressure"] = (so | (~dead & ((b["is_pressure"] == 1) | bat_any))).astype(int)
    b["bowl_pressure"] = (so | (~dead & ((b["is_pressure"] == 1) | bowl_any))).astype(int)
    b["bat_tier"] = np.where(b["bat_pressure"] == 1, "high", np.where(dead, "low", "normal"))
    b["bowl_tier"] = np.where(b["bowl_pressure"] == 1, "high", np.where(dead, "low", "normal"))

    print(f"Live-chase window: win probability {LIVE_LOW:.0%}-{LIVE_HIGH:.0%}")
    print("\nPitch factor spread (1.0 = average scoring):")
    print(b["pitch_factor"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(2).to_string())
    print("\nShare of deliveries flagged:")
    for c in ["is_pressure", "dead_game"] + BAT_FLAGS + BOWL_FLAGS + ["bat_pressure", "bowl_pressure"]:
        print(f"  {c:16s} {b[c].mean():6.1%}   ({b[c].sum():,} balls)")

    print("\nPressure tiers:")
    print(pd.DataFrame({"batting": b["bat_tier"].value_counts(normalize=True),
                        "bowling": b["bowl_tier"].value_counts(normalize=True)}).round(3).to_string())

    print("\nOverlap: share of each personal flag that is ALSO a high-leverage ball")
    for c in BAT_FLAGS + BOWL_FLAGS:
        print(f"  {c:16s} {b.loc[b[c] == 1, 'is_pressure'].mean():.1%}")

    print("\nCollapse arrivals by innings and phase:")
    arr = b[b["collapse"] == 1].drop_duplicates(["match_id", "innings", "striker_id"])
    print(pd.crosstab(arr["phase"], arr["innings"]).to_string())

    print("\n---- League outcomes in each situation vs NORMAL balls in the same phase ----")
    for c in BAT_FLAGS:
        print(f"\nBatter: {c}  (runs off bat per ball faced, dismissals per ball)")
        print(baseline_table(b, c, "bat").to_string())
    for c in BOWL_FLAGS:
        print(f"\nBowler: {c}  (runs conceded per ball, wickets per ball)")
        print(baseline_table(b, c, "bowl").to_string())

    b.to_csv(OUT / "ball_pressure.csv", index=False)
    print(f"\nSaved {OUT / 'ball_pressure.csv'}")


if __name__ == "__main__":
    main()
