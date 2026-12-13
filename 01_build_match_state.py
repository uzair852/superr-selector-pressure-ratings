"""
Step 1: Rebuild the match situation before every delivery.

Input : data/ball_by_ball.csv, data/matches.csv, data/competitions.csv
Output: outputs/ball_state.csv  (one row per delivery, with match context)

Conventions
- Team total     = runs off bat + extras1_runs + extras_2_runs
- Legal ball     = not a wide and not a no-ball ('Overstep' and 'other' are no-balls)
- Ball faced     = every delivery except wides (no-balls count as faced)
- Bowler conceded= runs off bat + wide runs + no-ball runs (byes/leg-byes NOT charged)
- Bowler wicket  = any dismissal except run out, retired out, obstructing the field
- Innings 3 and 4 are super overs and are flagged with is_super_over = 1
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

NO_BALL_TYPES = {"Overstep", "other"}
NON_BOWLER_WICKETS = {"RunOut", "Retire Out", "Obstracting the field", "Obstructing the field"}


def load():
    balls = pd.read_csv(DATA / "ball_by_ball.csv", low_memory=False)
    matches = pd.read_csv(DATA / "matches.csv")
    comps = pd.read_csv(DATA / "competitions.csv")
    matches = matches.merge(comps[["comp_id", "comp_name", "match_format"]], on="comp_id", how="left")
    return balls, matches


def add_delivery_flags(b):
    et = b["extras_type"].fillna("")
    b["is_wide"] = (et == "wide").astype(int)
    b["is_noball"] = et.isin(NO_BALL_TYPES).astype(int)
    b["is_legal"] = 1 - b["is_wide"] - b["is_noball"]
    b["ball_faced"] = 1 - b["is_wide"]

    b["total_runs"] = b["runs"] + b["extras1_runs"] + b["extras_2_runs"]

    # Runs charged to the bowler: bat runs + wides + no-ball penalty (not byes/leg-byes)
    wide_runs = np.where(b["is_wide"] == 1, b["extras1_runs"], 0)
    nb_runs = np.where(b["is_noball"] == 1, b["extras1_runs"], 0)
    b["bowler_runs"] = b["runs"] + wide_runs + nb_runs

    dt = b["dismissal_type"].fillna("")
    b["bowler_wicket"] = (b["is_wicket"] & (dt != "") & ~dt.isin(NON_BOWLER_WICKETS)).astype(int)
    b["team_wicket"] = (b["is_wicket"] & (dt != "Retire Out")).astype(int)
    b["is_dot"] = ((b["total_runs"] == 0) & (b["is_legal"] == 1)).astype(int)
    b["is_boundary"] = (b["is_four"] | b["is_six"]).astype(int)
    return b


def add_running_state(b):
    b = b.sort_values(["match_id", "innings", "innings_ball_num"]).reset_index(drop=True)
    g = b.groupby(["match_id", "innings"])

    # State BEFORE this delivery
    b["score_before"] = g["total_runs"].cumsum() - b["total_runs"]
    b["wkts_before"] = g["team_wicket"].cumsum() - b["team_wicket"]
    b["legal_before"] = g["is_legal"].cumsum() - b["is_legal"]
    return b


def add_match_context(b, matches):
    m = matches.copy()
    b = b.merge(
        m[["match_id", "comp_id", "comp_name", "match_format", "match_date", "stage", "knock_out",
           "first_inn_revised_overs", "second_inn_revised_overs", "revised_target", "win_team_id"]],
        on="match_id", how="left",
    )
    b["is_ipl"] = b["comp_name"].str.contains("IPL", na=False).astype(int)
    b["is_super_over"] = (b["innings"] >= 3).astype(int)

    # Balls available in this innings. The 'revised_overs' columns are stored in BALLS (e.g. 114 = 19 overs).
    revised = np.where(b["innings"] == 1, b["first_inn_revised_overs"], b["second_inn_revised_overs"])
    revised = pd.Series(revised).fillna(120)
    revised = np.where(b["is_super_over"] == 1, 6, revised)
    b["innings_balls"] = revised.astype(int)
    b["balls_left"] = (b["innings_balls"] - b["legal_before"]).clip(lower=0)

    # Target for chasing innings (2nd innings, and 2nd super-over innings)
    totals = b.groupby(["match_id", "innings"])["total_runs"].sum().rename("innings_total").reset_index()
    first = totals[totals["innings"] == 1][["match_id", "innings_total"]].rename(columns={"innings_total": "first_inn_total"})
    so1 = totals[totals["innings"] == 3][["match_id", "innings_total"]].rename(columns={"innings_total": "so1_total"})
    b = b.merge(first, on="match_id", how="left").merge(so1, on="match_id", how="left")

    target = np.where(b["innings"] == 2,
                      b["revised_target"].fillna(b["first_inn_total"] + 1),
                      np.where(b["innings"] == 4, b["so1_total"] + 1, np.nan))
    b["target"] = target
    b["is_chase"] = b["innings"].isin([2, 4]).astype(int)
    b["runs_needed"] = b["target"] - b["score_before"]

    with np.errstate(divide="ignore", invalid="ignore"):
        b["crr"] = np.where(b["legal_before"] > 0, b["score_before"] * 6 / b["legal_before"], np.nan)
        b["rrr"] = np.where((b["is_chase"] == 1) & (b["balls_left"] > 0),
                            b["runs_needed"] * 6 / b["balls_left"], np.nan)

    max_wkts = np.where(b["is_super_over"] == 1, 2, 10)
    b["wkts_in_hand"] = max_wkts - b["wkts_before"]

    over_no = b["overid"]
    b["phase"] = np.select([b["is_super_over"] == 1, over_no <= 6, over_no <= 15],
                           ["super_over", "powerplay", "middle"], default="death")
    b = b.drop(columns=["first_inn_total", "so1_total"])
    return b


def validate(b, matches):
    """Check reconstructed totals against the written result where the chasing side won by wickets."""
    tot = b[b["innings"] <= 2].groupby(["match_id", "innings"])["total_runs"].sum().unstack()
    tot.columns = ["inn1", "inn2"]
    res = matches.set_index("match_id")["result"].astype(str)
    chased = res.str.contains("Wicket", case=False) & ~res.str.contains("DLS|D/L|Super", case=False)
    t = tot.join(chased.rename("chased"), how="inner")
    t = t[t["chased"]]
    ok = (t["inn2"] > t["inn1"]).mean()
    print(f"Validation: chasing team's total > first innings in {ok:.1%} of {len(t)} 'won by wickets' games")


def main():
    balls, matches = load()
    b = add_delivery_flags(balls)
    b = add_running_state(b)
    b = add_match_context(b, matches)
    validate(b, matches)

    print("Deliveries:", len(b), "| Matches:", b["match_id"].nunique())
    print(b.groupby("match_format")["match_id"].nunique().rename("matches").to_string())
    print("\nSample of a chase:")
    cols = ["match_id", "innings", "overid", "over_ball_num", "score_before", "wkts_before",
            "balls_left", "target", "runs_needed", "rrr", "phase"]
    print(b[b["innings"] == 2][cols].tail(6).to_string(index=False))

    b.to_csv(OUT / "ball_state.csv", index=False)
    print(f"\nSaved {OUT / 'ball_state.csv'}")


if __name__ == "__main__":
    main()
