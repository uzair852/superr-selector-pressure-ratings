"""
Step 5: Stability checks, alternative settings, auction availability, and final tables.

Input : outputs/ball_values.csv, outputs/batting_ratings.csv, outputs/bowling_ratings.csv,
        outputs/ball_pressure.csv (win probability only), data/competition_team_player_mapping.csv,
        data/competitions.csv
        OPTIONAL data/retentions.csv with columns: player_name,status   (status = retained or released)
Output: outputs/final_batting.csv, outputs/final_bowling.csv   (every eligible player, all checks)
        outputs/sensitivity_summary.csv

A. Resampling (bootstrap): matches are redrawn with replacement N_BOOT times and every rating is
   recalculated. For each player this gives a 90% range for his rating and the share of redraws
   in which he finishes in the top 10 and top 20.
B. Alternative settings: the ranking is rebuilt under seven different choices. For each we report
   how closely it tracks the main ranking and how many of the main top 10 stay in the top 10.
C. Auction availability: IPL 2026 squad (from the data pack), national side, last match in the data,
   and retained/released status once data/retentions.csv is supplied.
   Pakistan players are flagged because they do not take part in the IPL.
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"

N_BOOT = 1000
SEED = 42
K = {"bat": {"skill": 1600, "pressure": 400}, "bowl": {"skill": 800, "pressure": 1600}}
MIN_PRESSURE_BALLS, MIN_MATCHES = 150, 15
IPL_2026_COMP_ID = 3298
ACTIVE_SINCE = "2026-01-01"
NOT_IN_IPL_NATIONS = {"Pakistan"}

ROLES = {
    "bat": dict(pid="striker_id", tier="bat_tier", opp_top="bowl_team_top", file="batting_ratings.csv", out="final_batting.csv"),
    "bowl": dict(pid="bowler_id", tier="bowl_tier", opp_top="bat_team_top", file="bowling_ratings.csv", out="final_bowling.csv"),
}


# ---------------------------------------------------------------- rating from any set of balls
def ball_value(d, role, wicket_mult=1.0):
    if role == "bat":
        return (d["runs"] - d["x_runs_bat"]) - wicket_mult * d["wkt_cost"] * (d["striker_out"] - d["x_out"])
    return (d["x_runs_bowl"] - d["bowler_runs"]) + wicket_mult * d["wkt_cost"] * (d["wkt_w"] - d["x_wkt_w"])


def rating_from_sums(live_sum, live_n, press_sum, press_n, role):
    ks, kp = K[role]["skill"], K[role]["pressure"]
    raw_live = live_sum / np.maximum(live_n, 1e-9)
    raw_press = press_sum / np.maximum(press_n, 1e-9)
    skill = raw_live * live_n / (live_n + ks)
    return 100 * (skill + (raw_press - skill) * press_n / (press_n + kp))


def player_match_table(d, role, high_mask=None, weight=None, wicket_mult=1.0):
    """Per player and match: weighted sums of value on live balls and on pressure balls."""
    cfg = ROLES[role]
    d = d[d[cfg["tier"]] != "low"]
    if role == "bat":
        d = d[d["ball_faced"] == 1]
    v = ball_value(d, role, wicket_mult).values
    hi = (d[cfg["tier"]] == "high").values if high_mask is None else high_mask.loc[d.index].values
    w = np.ones(len(d)) if weight is None else np.where(hi, weight.loc[d.index].values, 1.0)
    t = pd.DataFrame({"player_id": d[cfg["pid"]].values, "match_id": d["match_id"].values,
                      "live_sum": v * w, "live_n": w, "press_sum": v * w * hi, "press_n": w * hi,
                      "press_balls": hi.astype(int)})
    return t.groupby(["player_id", "match_id"], as_index=False).sum()


def ratings_table(pm, role):
    g = pm.groupby("player_id").agg(live_sum=("live_sum", "sum"), live_n=("live_n", "sum"),
                                    press_sum=("press_sum", "sum"), press_n=("press_n", "sum"),
                                    press_balls=("press_balls", "sum"),
                                    matches=("press_balls", lambda x: (x > 0).sum()))
    g["rating"] = rating_from_sums(g["live_sum"], g["live_n"], g["press_sum"], g["press_n"], role)
    return g


# ---------------------------------------------------------------- A. bootstrap
def bootstrap(pm, eligible_ids, role, rng):
    pm = pm[pm["player_id"].isin(eligible_ids)]
    players = np.array(sorted(eligible_ids))
    p_idx = np.searchsorted(players, pm["player_id"].values)
    matches, m_idx = np.unique(pm["match_id"].values, return_inverse=True)
    cols = [pm[c].values for c in ["live_sum", "live_n", "press_sum", "press_n"]]
    n_p, n_m = len(players), len(matches)
    ratings = np.zeros((N_BOOT, n_p))
    for i in range(N_BOOT):
        w = np.bincount(rng.integers(0, n_m, n_m), minlength=n_m)[m_idx]
        s = [np.bincount(p_idx, weights=c * w, minlength=n_p) for c in cols]
        ratings[i] = rating_from_sums(s[0], s[1], s[2], s[3], role)
    ranks = (-ratings).argsort(axis=1).argsort(axis=1) + 1
    return pd.DataFrame({"player_id": players,
                         "rating_low": np.percentile(ratings, 5, axis=0),
                         "rating_high": np.percentile(ratings, 95, axis=0),
                         "top10_share": (ranks <= 10).mean(axis=0),
                         "top20_share": (ranks <= 20).mean(axis=0),
                         "rank_median": np.median(ranks, axis=0)})


# ---------------------------------------------------------------- B. alternative settings
def scenarios(v, role):
    cfg = ROLES[role]
    live15 = ~((v["innings"] == 2) & (v["wp"].between(0.10, 0.15) | v["wp"].between(0.85, 0.90)))
    return {
        "leverage_only": dict(d=v, high_mask=(v["is_pressure"] == 1) & (v[cfg["tier"]] == "high")),
        "leverage_weighted": dict(d=v, weight=v["li_weight"]),
        "wicket_cost_x2": dict(d=v, wicket_mult=2.0),
        "live_window_15_85": dict(d=v[live15]),
        "ipl_only": dict(d=v[v["is_ipl"] == 1]),
        "top_opposition_only": dict(d=v[v[cfg["opp_top"]] == 1]),
        "since_2024": dict(d=v[v["match_date"] >= "2024-01-01"]),
    }


def run_scenarios(v, base, role):
    elig = base.index
    out, summary = pd.DataFrame(index=elig), []
    base_top10 = set(base["rating"].nlargest(10).index)
    for name, kw in scenarios(v, role).items():
        d = kw.pop("d")
        r = ratings_table(player_match_table(d, role, **kw), role)["rating"].reindex(elig)
        # players with no balls under this setting (e.g. never played IPL) are left out of that check
        rk = r.rank(ascending=False)
        out[f"rank_{name}"] = rk
        both = r.notna()
        top10 = set(r.nlargest(10).index)
        summary.append(dict(role=role, setting=name, players_rated=int(both.sum()),
                            rank_correlation=round(base.loc[both, "rating"].corr(r[both], method="spearman"), 2),
                            main_top10_still_top10=len(base_top10 & top10),
                            main_top10_still_top20=int((rk.reindex(list(base_top10)) <= 20).sum())))
    out["settings_in_top10"] = (out.filter(like="rank_") <= 10).sum(axis=1)
    out["settings_in_top20"] = (out.filter(like="rank_") <= 20).sum(axis=1)
    return out, pd.DataFrame(summary)


# ---------------------------------------------------------------- C. availability
def availability(v, role):
    cfg = ROLES[role]
    mp = pd.read_csv(DATA / "competition_team_player_mapping.csv")
    comps = pd.read_csv(DATA / "competitions.csv")
    ipl = mp[mp["comp_id"] == IPL_2026_COMP_ID].drop_duplicates("player_id")[["player_id", "team_name"]]
    ipl = ipl.rename(columns={"team_name": "ipl_2026_team"})
    t20i = mp.merge(comps[["comp_id", "match_format"]], on="comp_id")
    t20i = t20i[t20i["match_format"] == "T20I"]
    nat = t20i.groupby("player_id")["team_name"].agg(lambda x: x.value_counts().index[0]).rename("national_side").reset_index()
    last = v.groupby(cfg["pid"])["match_date"].max().rename("last_match").reset_index().rename(columns={cfg["pid"]: "player_id"})
    a = last.merge(ipl, on="player_id", how="left").merge(nat, on="player_id", how="left")
    a["ipl_2026_team"] = a["ipl_2026_team"].fillna("none")
    a["national_side"] = a["national_side"].fillna("uncapped / not in T20I data")
    return a


def add_status(f):
    path = DATA / "retentions.csv"
    f["retention_status"] = "not yet known"
    if path.exists():
        ret = pd.read_csv(path)
        ret["key"] = ret["player_name"].str.strip().str.lower()
        status = ret.drop_duplicates("key").set_index("key")["status"].str.strip().str.lower()
        f["retention_status"] = f["player_name"].str.strip().str.lower().map(status).fillna("not listed")
        print(f"  retentions.csv loaded: {len(ret)} rows, matched {(f['retention_status'] != 'not listed').sum()} rated players")
    in_ipl = f["ipl_2026_team"] != "none"
    f["auction_status"] = np.select(
        [f["national_side"].isin(NOT_IN_IPL_NATIONS),
         f["last_match"] < ACTIVE_SINCE,
         f["retention_status"] == "retained",
         f["retention_status"] == "released",
         in_ipl & f["ipl_2026_team"].eq("Rajasthan Royals"),
         in_ipl],
        ["not in IPL (Pakistan)", "inactive since 2025", "retained", "AVAILABLE (released)",
         "RR squad 2026 (await retention list)", "other IPL squad 2026 (await retention list)"],
        default="AVAILABLE (no IPL 2026 contract)")
    return f


def main():
    pd.set_option("display.width", 250)
    rng = np.random.default_rng(SEED)
    v = pd.read_csv(OUT / "ball_values.csv", low_memory=False)
    wp = pd.read_csv(OUT / "ball_pressure.csv", usecols=["match_id", "innings", "innings_ball_num", "wp"], low_memory=False)
    v = v.merge(wp, on=["match_id", "innings", "innings_ball_num"], how="left")

    summaries = []
    for role, cfg in ROLES.items():
        print(f"\n================ {role.upper()} ================")
        r = pd.read_csv(OUT / cfg["file"])
        elig = r[r["eligible"] == 1].copy()

        pm = player_match_table(v, role)
        base = ratings_table(pm, role).reindex(elig["player_id"])
        check = np.abs(base["rating"].values - elig["pressure_rating"].values).max()
        print(f"  Rebuilt ratings match script 4 (largest difference {check:.4f})")

        boot = bootstrap(pm, set(elig["player_id"]), role, rng)
        scen, summ = run_scenarios(v, base, role)
        summaries.append(summ)

        f = (elig.merge(boot, on="player_id").merge(scen.reset_index(), on="player_id")
                 .merge(availability(v, role), on="player_id", how="left"))
        f = add_status(f).sort_values("pressure_rating", ascending=False).reset_index(drop=True)
        f["rank"] = np.arange(1, len(f) + 1)
        avail = f["auction_status"].str.startswith("AVAILABLE")
        f["available_rank"] = np.where(avail, avail.cumsum(), np.nan)
        f.to_csv(OUT / cfg["out"], index=False)

        print("\n  How the ranking holds up under alternative settings:")
        print("  " + summ.drop(columns="role").to_string(index=False).replace("\n", "\n  "))

        cols = ["rank", "player_name", "pressure_rating", "rating_low", "rating_high", "top10_share", "top20_share",
                "settings_in_top10", "settings_in_top20", "pressure_balls", "national_side", "auction_status"]
        print("\n  OVERALL TOP 15 (all eligible players)")
        print("  " + f[cols].head(15).round(2).to_string(index=False).replace("\n", "\n  "))
        cols2 = ["available_rank", "rank", "player_name", "pressure_rating", "rating_low", "rating_high", "top20_share",
                 "settings_in_top20", "pressure_balls", "ipl_share", "last_match", "national_side", "auction_status"]
        print("\n  TOP 15 CURRENTLY AVAILABLE FOR THE AUCTION (before the retention lists)")
        print("  " + f.loc[avail, cols2].head(15).round(2).to_string(index=False).replace("\n", "\n  "))
        print("\n  Auction status of eligible players:")
        print("  " + f["auction_status"].value_counts().to_string().replace("\n", "\n  "))

    pd.concat(summaries).to_csv(OUT / "sensitivity_summary.csv", index=False)
    print(f"\nSaved final_batting.csv, final_bowling.csv and sensitivity_summary.csv in {OUT}")


if __name__ == "__main__":
    main()
