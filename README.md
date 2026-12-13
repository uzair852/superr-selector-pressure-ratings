# Who Delivers When It Matters: T20 Pressure Ratings

Defining pressure in T20 cricket, measuring how players perform under it, and ranking the 10 best batters and 10 best bowlers under pressure.

Built for **SupeRR Selector Season 2**, a Rajasthan Royals analytics challenge hosted on Unstop. The ball-by-ball dataset (IPL and T20 Internationals, 2022–2026) was provided by Rajasthan Royals for the competition and is **not included** in this repository, in line with the competition rules. My submitted report and charts are shared with the organisers' permission.

📄 **Full report:** [`report/SupeRR_Selector_Report_Syed_Uzair.pdf`](report/SupeRR_Selector_Report_Syed_Uzair.pdf)

---

## The question

Most "clutch" rankings use strike rate or economy in the death overs. That misses most of what pressure is: needing 38 off the last over is not pressure (the game is gone), while a bowler hit for 14 off three balls in the eighth over is under real pressure. This project builds a definition of pressure that captures both, and a fair way to measure performance under it.

## Results

Ratings are runs added (batters) or saved (bowlers) per 100 pressure balls, against what an average player would be expected to do in the same situation.

| # | Batter | Rating | Bowler | Rating |
|---|---|---|---|---|
| 1 | Yashasvi Jaiswal | 33.4 | Jasprit Bumrah | 19.8 |
| 2 | Tim David | 30.2 | Sunil Narine | 17.5 |
| 3 | Suryakumar Yadav | 21.8 | Nathan Ellis | 16.0 |
| 4 | Andre Russell | 20.9 | Bhuvneshwar Kumar | 13.6 |
| 5 | Abhishek Sharma | 20.8 | Wanindu Hasaranga | 13.4 |
| 6 | Heinrich Klaasen | 18.7 | Josh Hazlewood | 12.8 |
| 7 | Josh Inglis | 15.4 | Haris Rauf | 12.7 |
| 8 | Mohammad Nawaz | 15.2 | Rashid Khan | 11.8 |
| 9 | Nicholas Pooran | 15.1 | Noor Ahmad | 11.7 |
| 10 | Phil Salt | 14.7 | Kuldeep Yadav | 11.5 |

The top two in each list finish in the top 10 in 80–98% of 1,000 resamples of the matches. From about 7th place down the players are close together, so their exact order is not meaningful.

![Top 10 batters with 90% ranges](outputs/charts/top10_batters_overall.png)

## How pressure is defined

Pressure has two layers, and a ball counts if either applies **and the game is still live**.

**1. Match pressure: how much the result depends on the next ball.**
A gradient-boosted win-probability model (separate models for each innings, monotonic constraints, scored out-of-fold by match) estimates the batting side's chance of winning before every ball. Leverage is the expected swing in win probability across the possible outcomes of that ball. The top 20% of balls by leverage are match-pressure balls; knockout games get a 1.25× boost.

- Chase model AUC on unseen matches: **0.90**, and well calibrated.
- The model also knows how many balls each batter at the crease has faced. In the same chase situation, one set and one new batter is the most tense position (leverage 3.6), ahead of two new batters (3.2) and two set batters (2.2).

![Win-probability calibration](outputs/charts/win_probability_calibration.png)

**2. Personal pressure: the situation the player himself is in.** Ten situations, each defined only from what happened *before* the ball, so successes are never cherry-picked:

| Batters | Bowlers |
|---|---|
| Arrived in a collapse (1st innings: before over 16; chase: any over, if live) | Hit earlier in the over (threshold scaled by pitch) |
| After 3 straight dot balls | Comeback overs after an expensive start |
| Batting with the tail | Ball after a boundary, on a slow pitch |
| Chase squeeze (required rate 3+ above current rate) | 50+ partnership to break |
| Facing a bowler who is on top in the match | Bowling to a set batter (strike rate scaled by pitch) |

**Design rules**
- **Pitch factor:** thresholds scale with the match's scoring rate so far; two sixes on a flat pitch are not the same as on a slow one.
- **Fresh overs:** being hit at the end of one over does not carry into the next.
- **Dead games removed:** chase balls with win probability outside 10–90% are excluded from both the pressure set and the normal baseline, so runs in lost causes cannot inflate anyone's numbers.

Every pressure situation is measurably harder than normal play in the same phase (for example, batters score 17% slower after arriving in a collapse; bowlers concede 30% more during a 50+ partnership).

![Pressure situations vs normal balls](outputs/charts/pressure_situations_vs_normal.png)

## How performance is measured

- **Ball value against expectation.** Gradient-boosted models (trained out-of-fold by match) predict expected runs and dismissal chance for each ball from the over, wickets, pitch factor, required rate, leverage, pressure situation, competition and opponent quality. Batter value = runs − expected runs − wicket cost × (out − expected out). Wicket cost comes from how expected innings totals fall when a wicket is lost (9.3 runs in the powerplay, 5.1 middle overs, 2.5 death).
- **Opponent quality and form.** Each opponent is rated using only earlier matches, split into his last four matches (form) and his older record. Both predict the next match; form carries about half the weight of the long-run record.
- **Wicket value.** A wicket is weighted by how many runs the dismissed batter was expected to add (a tail-ender's wicket ≈ 0.82, a strong top-order batter's ≈ 1.08).
- **Ratings with shrinkage.** A player's live-ball value is shrunk towards the league average, and his pressure value towards his own level. Shrinkage strength was tuned on held-out data: ratings from half of each player's matches predict his pressure performance in the other half (error falls from 27 to 21 runs per 100 balls).
- **Eligibility:** 150+ pressure balls across 15+ matches (141 batters, 155 bowlers).

## Robustness

- **Bootstrap:** matches resampled 1,000 times, giving a 90% range for every rating.
- **Seven alternative settings** (leverage-only pressure, 15–85% live window, top opposition only, IPL only, since 2024, leverage weighting, doubled wicket cost). Rank correlation with the main ranking is 0.77–0.98. With leverage-only pressure, all 20 top-10 players stay in the top 20.

## Pressure profiles

Why each player is on the list: value by innings, phase and pressure situation.

![Batter pressure profiles](outputs/charts/profile_batters.png)
![Bowler pressure profiles](outputs/charts/profile_bowlers.png)

## Repository structure

```
superr_selector/
├── 01_build_match_state.py     # rebuilds score, wickets, balls left, target, required rate before every ball
├── 02_win_prob_leverage.py     # win-probability models, leverage index, match-pressure balls
├── 03_personal_pressure.py     # pitch factor, live/dead games, the ten personal-pressure situations
├── 04_player_ratings.py        # expected-value models, opponent form, wicket value, ratings, held-out validation
├── 05_stability_and_final.py   # bootstrap, alternative settings, final tables
├── 06_rr_analysis_and_charts.py# Rajasthan Royals squad analysis by role, and report charts
├── 07_player_profiles.py       # pressure profiles for the top 10 batters and bowlers
├── report/                     # submitted report (PDF)
├── outputs/charts/             # charts used in the report
├── data/                       # competition data (not included)
└── requirements.txt
```

## Running it

The data pack is not public, so the pipeline can only be run with access to the competition files. With them in `data/` (`ball_by_ball.csv`, `matches.csv`, `competitions.csv`, `teams.csv`, `competition_team_player_mapping.csv`):

```bash
conda create -n superr python=3.11 -y
conda activate superr
pip install -r requirements.txt
python 01_build_match_state.py
python 02_win_prob_leverage.py
python 03_personal_pressure.py
python 04_player_ratings.py
python 05_stability_and_final.py
python 06_rr_analysis_and_charts.py
python 07_player_profiles.py
```

All random seeds are fixed. A full run takes a few minutes on a laptop.

## Limitations

- Pressure performance is only partly repeatable (held-out correlation 0.26 for batters, 0.18 for bowlers), which is why every rating comes with a range.
- First-innings pressure is less precise than chase pressure, because there is no target.
- Several thresholds are judgement calls; the robustness checks show the rankings are not sensitive to them.
- The data covers IPL and T20Is only; fielding and captaincy are not included.
- Adding ball-by-ball data from other franchise leagues would roughly double the pressure sample for overseas players.

## Acknowledgements

Built for SupeRR Selector Season 2 (Rajasthan Royals × Unstop). Dataset © Rajasthan Royals, used under the competition terms and not redistributed. Built with AI assistance; the pressure definition, design decisions and final rankings are my own.

**Author:** Syed Uzair
