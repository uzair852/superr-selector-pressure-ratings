"""
Step 6: Rajasthan Royals squad analysis (IPL 2026) and charts for the report.

Input : outputs/ball_values.csv, outputs/ball_pressure.csv, outputs/final_batting.csv,
        outputs/final_bowling.csv, data/teams.csv
        OPTIONAL data/retentions.csv (player_name,status) - marks RR players as retained or released
Output: outputs/rr_team_by_role.csv, outputs/rr_players_2026.csv, outputs/allrounders.csv
        outputs/charts/*.png

All "value" numbers are runs per 100 balls against expectation on live balls
(batting: runs added, bowling: runs saved). Positive is good.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"
CHARTS = OUT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

IPL_2026_COMP_ID = 3298
RR = "Rajasthan Royals"
SHORT = {"Chennai Super Kings": "CSK", "Delhi Capitals": "DC", "Gujarat Titans": "GT", "Kolkata Knight Riders": "KKR",
         "Lucknow Super Giants": "LSG", "Mumbai Indians": "MI", "Punjab Kings": "PBKS", "Rajasthan Royals": "RR",
         "Royal Challengers Bengaluru": "RCB", "Sunrisers Hyderabad": "SRH"}

# Chart style
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, MUTED = "#2a78d6", "#eb6834", "#b9b8b2"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": GRID, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlelocation": "left"})


def clean(ax, grid_axis="x"):
    for s in ["top", "right", "left", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(CHARTS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved charts/{name}")


# ---------------------------------------------------------------- data
def load():
    v = pd.read_csv(OUT / "ball_values.csv", low_memory=False)
    cols = ["match_id", "innings", "innings_ball_num", "comp_id", "batting_team_id", "bowling_team_id", "batting_order",
            "wp", "train_ok", "bat_won", "collapse", "dot_squeeze", "tail_shepherd", "chase_squeeze", "hot_bowler",
            "over_hit", "spell_hit", "after_boundary", "big_partnership", "set_batter", "is_super_over"]
    p = pd.read_csv(OUT / "ball_pressure.csv", usecols=cols, low_memory=False)
    v = v.merge(p, on=["match_id", "innings", "innings_ball_num"], how="left")
    teams = pd.read_csv(DATA / "teams.csv").drop_duplicates("team_id").set_index("team_id")["team_name"]
    v["bat_team"] = v["batting_team_id"].map(teams)
    v["bowl_team"] = v["bowling_team_id"].map(teams)
    return v


def retention_map():
    path = DATA / "retentions.csv"
    if not path.exists():
        return {}
    r = pd.read_csv(path)
    return dict(zip(r["player_name"].str.strip().str.lower(), r["status"].str.strip().str.lower()))


# ---------------------------------------------------------------- RR tables
def rr_tables(v):
    i = v[v["comp_id"] == IPL_2026_COMP_ID].copy()
    bat = i[(i["ball_faced"] == 1) & (i["bat_tier"] != "low")].copy()
    bat["role"] = pd.cut(bat["batting_order"], [0, 3, 5, 8], labels=["Top order (1-3)", "Middle order (4-5)", "Lower middle (6-8)"])
    bowl = i[(i["bowl_tier"] != "low") & (i["phase"] != "super_over")].copy()
    bowl["role"] = bowl["phase"].map({"powerplay": "Powerplay bowling", "middle": "Middle-overs bowling", "death": "Death bowling"})

    def team_role(d, team_col, val, tier):
        allb = d.groupby([team_col, "role"], observed=True)[val].mean().mul(100).rename("value_all")
        pres = d[d[tier] == "high"].groupby([team_col, "role"], observed=True)[val].mean().mul(100).rename("value_pressure")
        t = pd.concat([allb, pres], axis=1).reset_index().rename(columns={team_col: "team"})
        t["rank_all"] = t.groupby("role", observed=True)["value_all"].rank(ascending=False).astype(int)
        t["rank_pressure"] = t.groupby("role", observed=True)["value_pressure"].rank(ascending=False).astype(int)
        return t

    team = pd.concat([team_role(bat, "bat_team", "bat_value", "bat_tier"),
                      team_role(bowl, "bowl_team", "bowl_value", "bowl_tier")])
    team.round(1).to_csv(OUT / "rr_team_by_role.csv", index=False)
    print("\nRAJASTHAN ROYALS IN IPL 2026, BY ROLE (value per 100 balls; rank out of 10 teams)")
    print(team[team["team"] == RR].drop(columns="team").round(1).to_string(index=False))

    runs = bat.groupby(["bat_team", "striker_name"])["runs"].sum().reset_index()
    tot = runs.groupby("bat_team")["runs"].sum()
    top = runs.sort_values("runs", ascending=False).groupby("bat_team").head(1).set_index("bat_team")
    dep = pd.DataFrame({"top_scorer": top["striker_name"], "share_of_team_runs": (100 * top["runs"] / tot).round(1)})
    top3 = bat[bat["batting_order"] <= 3].groupby("bat_team")["runs"].sum()
    dep["top3_positions_share"] = (100 * top3 / tot).round(1)
    print("\nDependence on the top order, IPL 2026 (share of the team's runs off the bat in live balls):")
    print(dep.sort_values("top3_positions_share", ascending=False).to_string())

    ret = retention_map()
    b = (bat[bat["bat_team"] == RR].groupby("striker_name")
         .agg(balls=("runs", "size"), runs=("runs", "sum"), value=("bat_value", "mean"),
              usual_position=("batting_order", "median")).reset_index().rename(columns={"striker_name": "player"}))
    hi = bat[(bat["bat_team"] == RR) & (bat["bat_tier"] == "high")].groupby("striker_name")["bat_value"].agg(["mean", "size"])
    b["pressure_value"] = b["player"].map(hi["mean"]) * 100
    b["pressure_balls"] = b["player"].map(hi["size"])
    b["strike_rate"] = 100 * b["runs"] / b["balls"]
    b["value"] *= 100
    b["discipline"] = "batting"
    w = (bowl[bowl["bowl_team"] == RR].groupby("bowler_name")
         .agg(balls=("is_legal", "sum"), runs=("bowler_runs", "sum"), wickets=("bowler_wicket", "sum"),
              value=("bowl_value", "mean")).reset_index().rename(columns={"bowler_name": "player"}))
    hi = bowl[(bowl["bowl_team"] == RR) & (bowl["bowl_tier"] == "high")].groupby("bowler_name")["bowl_value"].agg(["mean", "size"])
    w["pressure_value"] = w["player"].map(hi["mean"]) * 100
    w["pressure_balls"] = w["player"].map(hi["size"])
    w["economy"] = 6 * w["runs"] / w["balls"]
    w["value"] *= 100
    w["discipline"] = "bowling"
    pl = pd.concat([b, w], ignore_index=True)
    pl["retention_status"] = pl["player"].str.lower().map(ret).fillna("not yet known")
    pl.round(1).to_csv(OUT / "rr_players_2026.csv", index=False)
    print("\nRR batters, IPL 2026 (30+ live balls):")
    print(b[b["balls"] >= 30].sort_values("balls", ascending=False)[
        ["player", "usual_position", "balls", "runs", "strike_rate", "value", "pressure_balls", "pressure_value"]].round(1).to_string(index=False))
    print("\nRR bowlers, IPL 2026 (30+ live balls):")
    print(w[w["balls"] >= 30].sort_values("balls", ascending=False)[
        ["player", "balls", "wickets", "economy", "value", "pressure_balls", "pressure_value"]].round(1).to_string(index=False))

    s = v[(v["bowler_name"] == "Sandeep Sharma") & (v["is_ipl"] == 1) & (v["bowl_tier"] != "low")].copy()
    s["season"] = s["match_date"].str[:4]
    ss = s.groupby("season").agg(balls=("is_legal", "sum"), runs=("bowler_runs", "sum"), wickets=("bowler_wicket", "sum"),
                                 value=("bowl_value", "mean"))
    ss["economy"] = 6 * ss["runs"] / ss["balls"]
    ss["value"] *= 100
    print("\nSandeep Sharma in the IPL by season (live balls):")
    print(ss[["balls", "wickets", "economy", "value"]].round(1).to_string())
    return team


def allrounders():
    bat = pd.read_csv(OUT / "final_batting.csv")
    bowl = pd.read_csv(OUT / "final_bowling.csv")
    a = bat[["player_id", "player_name", "rank", "pressure_rating", "pressure_balls", "pressure_sr", "national_side",
             "auction_status", "last_match"]].merge(
        bowl[["player_id", "rank", "pressure_rating", "pressure_balls", "pressure_econ"]], on="player_id",
        suffixes=("_bat", "_bowl"))
    a["combined_rating"] = a["pressure_rating_bat"] + a["pressure_rating_bowl"]
    a = a.sort_values("combined_rating", ascending=False)
    a.round(2).to_csv(OUT / "allrounders.csv", index=False)
    cols = ["player_name", "combined_rating", "rank_bat", "pressure_rating_bat", "rank_bowl", "pressure_rating_bowl",
            "national_side", "auction_status"]
    print(f"\nALL-ROUNDERS: {len(a)} players are eligible in BOTH lists. Top 12 by combined pressure rating:")
    print(a[cols].head(12).round(1).to_string(index=False))
    av = a[a["auction_status"].str.startswith("AVAILABLE")]
    print("\nAll-rounders currently available:")
    print(av[cols].head(10).round(1).to_string(index=False))


# ---------------------------------------------------------------- charts
def chart_team_roles(team):
    roles = ["Top order (1-3)", "Middle order (4-5)", "Lower middle (6-8)",
             "Powerplay bowling", "Middle-overs bowling", "Death bowling"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    for ax, role in zip(axes.ravel(), roles):
        d = team[team["role"] == role].sort_values("value_all")
        colors = [BLUE if t == RR else MUTED for t in d["team"]]
        ax.barh([SHORT[t] for t in d["team"]], d["value_all"], color=colors, height=0.62)
        ax.axvline(0, color=INK2, linewidth=1)
        rr = d[d["team"] == RR].iloc[0]
        ax.set_title(f"{role}: RR rank {rr['rank_all']} of 10")
        clean(ax)
    fig.suptitle("Rajasthan Royals by role, IPL 2026", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.925, "Runs added (batting) or saved (bowling) per 100 live balls, against expectation. Right of zero is better than expected.",
             color=INK2, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "rr_by_role_2026.png")


def chart_rankings(file, title, name, available_only):
    f = pd.read_csv(OUT / file)
    if available_only:
        f = f[f["auction_status"].str.startswith("AVAILABLE")]
    f = f.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = np.arange(len(f))
    ax.hlines(y, f["rating_low"], f["rating_high"], color=MUTED, linewidth=2)
    ax.scatter(f["pressure_rating"], y, s=70, color=BLUE, zorder=3, edgecolor=SURFACE, linewidth=2)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(f["player_name"], color=INK)
    for yi, (r, hi) in enumerate(zip(f["pressure_rating"], f["rating_high"])):
        ax.text(hi + 0.6, yi, f"{r:.1f}", va="center", color=INK2, fontsize=9)
    ax.set_xlabel("Pressure rating: runs per 100 pressure balls against expectation")
    ax.set_title(title)
    clean(ax)
    fig.text(0.01, -0.02, "Dot = rating. Line = 90% range from redrawing the matches 1,000 times.", color=INK2, fontsize=9)
    save(fig, name)


def chart_calibration(v):
    e = v[(v["innings"] == 2) & (v["train_ok"] == 1) & v["wp"].notna()].copy()
    e["bin"] = pd.cut(e["wp"], np.linspace(0, 1, 11))
    c = e.groupby("bin", observed=True).agg(pred=("wp", "mean"), actual=("bat_won", "mean"))
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1)
    ax.plot(100 * c["pred"], 100 * c["actual"], color=BLUE, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.text(62, 52, "perfect calibration", color=INK2, fontsize=9, rotation=42)
    ax.set_xlabel("Predicted chance the chasing side wins (%)")
    ax.set_ylabel("How often it actually won (%)")
    ax.set_title("Win-probability model in chases, on matches it never saw")
    clean(ax, "both")
    save(fig, "win_probability_calibration.png")


def chart_situations(v):
    r = v[v["is_super_over"] == 0]
    labels = {"is_pressure": "High-leverage ball", "collapse": "Arrived in a collapse", "dot_squeeze": "After 3 dot balls",
              "tail_shepherd": "Batting with the tail", "chase_squeeze": "Chase squeeze", "hot_bowler": "Facing a bowler on top",
              "over_hit": "Hit earlier in the over", "spell_hit": "Comeback overs", "after_boundary": "Ball after a boundary",
              "big_partnership": "50+ partnership", "set_batter": "Bowling to a set batter"}

    def rel(d, flags, val, tier):
        base = d[d[tier] == "normal"].groupby("phase")[val].mean()
        out = {}
        for f in flags:
            s = d[(d[f] == 1) & (d[tier] == "high")]
            out[labels[f]] = 100 * (s[val].sum() / s["phase"].map(base).sum() - 1)
        return pd.Series(out).sort_values()

    bat = rel(r[r["ball_faced"] == 1], ["is_pressure", "collapse", "dot_squeeze", "tail_shepherd", "chase_squeeze", "hot_bowler"], "runs", "bat_tier")
    bowl = rel(r, ["is_pressure", "over_hit", "spell_hit", "after_boundary", "big_partnership", "set_batter"], "bowler_runs", "bowl_tier")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, s, col, ttl in [(axes[0], bat, BLUE, "Batters: scoring rate vs normal balls in the same phase"),
                            (axes[1], bowl, ORANGE, "Bowlers: runs conceded vs normal balls in the same phase")]:
        ax.barh(s.index, s.values, color=col, height=0.6)
        ax.axvline(0, color=INK2, linewidth=1)
        for yi, x in enumerate(s.values):
            ax.text(x + (0.6 if x >= 0 else -0.6), yi, f"{x:+.0f}%", va="center", ha="left" if x >= 0 else "right", color=INK2, fontsize=9)
        ax.set_title(ttl)
        ax.margins(x=0.18)
        clean(ax)
        ax.tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    save(fig, "pressure_situations_vs_normal.png")


def main():
    pd.set_option("display.width", 250)
    v = load()
    team = rr_tables(v)
    allrounders()
    print("\nCharts:")
    chart_team_roles(team)
    chart_calibration(v)
    chart_situations(v)
    chart_rankings("final_batting.csv", "Top 10 batters under pressure (all eligible players)", "top10_batters_overall.png", False)
    chart_rankings("final_bowling.csv", "Top 10 bowlers under pressure (all eligible players)", "top10_bowlers_overall.png", False)
    chart_rankings("final_batting.csv", "Top 10 available batters under pressure", "top10_batters_available.png", True)
    chart_rankings("final_bowling.csv", "Top 10 available bowlers under pressure", "top10_bowlers_available.png", True)
    print(f"\nSaved tables in {OUT} and charts in {CHARTS}")


if __name__ == "__main__":
    main()
