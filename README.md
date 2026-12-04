# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Chapo1245/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-chapo124574/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Chapo1245/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-chapo124574/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): rank the eligible Roblox games (under 25k visits) most likely to pass 100k visits in the next 30 days.

## Approach

- **Model:** ridge regression (l2 = 3.0) on log1p(30-day gain), 21 features: visit / favorite / session / age levels, last-day / last-3 / last-7 / 14-day levels, max-day share (spike penalty), log-linear slope and residual on the active window (days since release), week-over-week ratio, last-1 / last-3, recent slope, release-aligned launch volume, second-max of the last 7 days, last-3 consistency, and trend deviation.
- **Policy:** a platform-drift statistic (median per-game recent log-level change across eligible games) picks the list length — drift below -0.005 means an empty week, above 0.20 a viral week (10 picks), above 0.05 a normal week (8 picks), otherwise a quiet week (3 picks). A week whose best predicted total is under 80k also returns empty; picks need a predicted total of at least 50k.
- **Validation (leave-one-snapshot-out on the 12 public practice snapshots):** mean 0.634, 9/12 passed at 0.4, 3/3 empty weeks correct. Dev examples: all 13 non-zero, deterministic, max 0.10 s per test (cap 2 s).

## Run

`python3 main.py <snapshot.in> <answer.out>` — reads one snapshot JSON, writes `{"ranked": [...]}`.

<sub>Entered on [make.fun](https://make.fun/?ref=wtacm6ft&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
