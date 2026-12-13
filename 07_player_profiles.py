"""
Step 7: Pressure profiles for the top 10 batters and top 10 bowlers.

Input : outputs/ball_values.csv, outputs/ball_pressure.csv, outputs/final_batting.csv, outputs/final_bowling.csv
Output: outputs/profiles_batting.csv, outputs/profiles_bowling.csv
        outputs/charts/profile_batters.png, outputs/charts/profile_bowlers.png

For each player and each pressure situation: value per 100 balls against expectation, on his
pressure balls in that situation (runs added for batters, runs saved for bowlers; positive is good).
This does not change the rankings. It explains where each player's rating comes from.
Cells with fewer than MIN_BALLS balls are left blank: too few balls to say anything.
The values are raw averages (not shrunk like the ratings), so they are noisier and larger than the
ratings. Read them as each player's pattern, not as precise numbers.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
CHARTS = OUT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

TOP_N = 10
MIN_BALLS = 30
COLOR_LIMIT = 60          # runs per 100 balls at which the colour is at full strength

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
CMAP = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "font.size": 10, "text.color": INK, "xtick.color": INK2, "ytick.color": INK})

BAT_SITUATIONS = {
    "Setting a total": lambda d: d["innings"] == 1,
    "Chasing": lambda d: d["innings"] == 2,
    "Powerplay": lambda d: d["phase"] == "powerplay",
    "Middle overs": lambda d: d["phase"] == "middle",
    "Death overs": lambda d: d["phase"] == "death",
    "High-leverage ball": lambda d: d["is_pressure"] == 1,
    "Arrived in a collapse": lambda d: d["collapse"] == 1,
    "After 3 dot balls": lambda d: d["dot_squeeze"] == 1,
    "Chase squeeze": lambda d: d["chase_squeeze"] == 1,
    "Facing a bowler on top": lambda d: d["hot_bowler"] == 1,
    "Batting with the tail": lambda d: d["tail_shepherd"] == 1,
}
BOWL_SITUATIONS = {
    "Bowling first": lambda d: d["innings"] == 1,
    "Defending a total": lambda d: d["innings"] == 2,
    "Powerplay": lambda d: d["phase"] == "powerplay",
    "Middle overs": lambda d: d["phase"] == "middle",
    "Death overs": lambda d: d["phase"] == "death",
    "High-leverage ball": lambda d: d["is_pressure"] == 1,
    "Hit earlier in the over": lambda d: d["over_hit"] == 1,
    "Comeback overs": lambda d: d["spell_hit"] == 1,
    "Ball after a boundary": lambda d: d["after_boundary"] == 1,
    "50+ partnership": lambda d: d["big_partnership"] == 1,
    "Bowling to a set batter": lambda d: d["set_batter"] == 1,
}


def load():
    v = pd.read_csv(OUT / "ball_values.csv", low_memory=False)
    flags = ["collapse", "dot_squeeze", "chase_squeeze", "hot_bowler", "tail_shepherd",
             "over_hit", "spell_hit", "after_boundary", "big_partnership", "set_batter"]
    p = pd.read_csv(OUT / "ball_pressure.csv", usecols=["match_id", "innings", "innings_ball_num"] + flags, low_memory=False)
    return v.merge(p, on=["match_id", "innings", "innings_ball_num"], how="left")


def profile(v, role):
    if role == "bat":
        top = pd.read_csv(OUT / "final_batting.csv").head(TOP_N)
        d = v[(v["ball_faced"] == 1) & (v["bat_tier"] == "high")]
        pid, val, sits = "striker_id", "bat_value", BAT_SITUATIONS
    else:
        top = pd.read_csv(OUT / "final_bowling.csv").head(TOP_N)
        d = v[v["bowl_tier"] == "high"]
        pid, val, sits = "bowler_id", "bowl_value", BOWL_SITUATIONS
    d = d[d[pid].isin(top["player_id"]) & (d["innings"] <= 2)]

    rows = []
    for _, p in top.iterrows():
        pdx = d[d[pid] == p["player_id"]]
        for name, rule in sits.items():
            s = pdx[rule(pdx)]
            rows.append(dict(rank=p["rank"], player=p["player_name"], situation=name, balls=len(s),
                             value=100 * s[val].mean() if len(s) else np.nan))
    t = pd.DataFrame(rows)
    t["shown"] = np.where(t["balls"] >= MIN_BALLS, t["value"], np.nan)
    t.round(1).to_csv(OUT / f"profiles_{'batting' if role == 'bat' else 'bowling'}.csv", index=False)
    return t, list(sits.keys())


def summarise(t, role):
    label = "BATTERS" if role == "bat" else "BOWLERS"
    print(f"\n{label}: strongest and weakest pressure situations (value per 100 balls, {MIN_BALLS}+ balls only)")
    phases = {"Setting a total", "Chasing", "Bowling first", "Defending a total", "Powerplay", "Middle overs", "Death overs"}
    for player, g in t.groupby("player", sort=False):
        s = g[g["shown"].notna() & ~g["situation"].isin(phases)].sort_values("shown", ascending=False)
        ph = g[g["shown"].notna() & g["situation"].isin(phases)].sort_values("shown", ascending=False)
        if s.empty:
            continue
        best = ", ".join(f"{r.situation} {r.shown:+.0f} ({r.balls} balls)" for r in s.head(2).itertuples())
        worst = s.iloc[-1]
        print(f"  {player}")
        print(f"     best phase/innings : {ph.iloc[0]['situation']} {ph.iloc[0]['shown']:+.0f}   "
              f"weakest: {ph.iloc[-1]['situation']} {ph.iloc[-1]['shown']:+.0f}")
        print(f"     best situations    : {best}")
        if len(s) >= 3:
            print(f"     weakest situation  : {worst['situation']} {worst['shown']:+.0f} ({worst['balls']} balls)")


def heatmap(t, cols, title, subtitle, name):
    players = t.drop_duplicates("player")["player"].tolist()
    m = t.pivot(index="player", columns="situation", values="shown").reindex(index=players, columns=cols)
    n = t.pivot(index="player", columns="situation", values="balls").reindex(index=players, columns=cols)
    fig, ax = plt.subplots(figsize=(13, 6.2))
    norm = TwoSlopeNorm(vmin=-COLOR_LIMIT, vcenter=0, vmax=COLOR_LIMIT)
    ax.imshow(np.clip(m.values, -COLOR_LIMIT, COLOR_LIMIT), cmap=CMAP, norm=norm, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            x = m.values[i, j]
            ax.text(j, i, "–" if np.isnan(x) else f"{x:+.0f}", ha="center", va="center",
                    color=INK2 if np.isnan(x) else INK, fontsize=9)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right")
    ax.set_yticks(range(len(players)))
    ax.set_yticklabels([f"{i + 1}. {p}" for i, p in enumerate(players)])
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(players)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.axvline(4.5, color=INK2, linewidth=1.2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.915, subtitle, color=INK2, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(CHARTS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved charts/{name}")


def main():
    pd.set_option("display.width", 250)
    v = load()
    note = (f"Runs per 100 pressure balls against expectation. Blue = better than expected, red = worse. "
            f"'–' = fewer than {MIN_BALLS} balls. Left of the line: innings and phase. Right: pressure situations.")
    tb, cb = profile(v, "bat")
    summarise(tb, "bat")
    tw, cw = profile(v, "bowl")
    summarise(tw, "bowl")
    print("\nCharts:")
    heatmap(tb, cb, "Where the top 10 batters do their damage under pressure", note, "profile_batters.png")
    heatmap(tw, cw, "Where the top 10 bowlers do their damage under pressure", note.replace("Runs per", "Runs saved per"),
            "profile_bowlers.png")


if __name__ == "__main__":
    main()
