# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Chapo1245/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-chapo124574/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Chapo1245/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-chapo124574/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout** bounty ($500 in USDC): rank the Roblox games under 25,000 visits most likely to pass 100,000 visits within 30 days.

## How it works

`main.py` (Python 3.13, standard library only, no network, deterministic)
reads a snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` (at
most 10 eligible game ids, most likely first) to `/output/<id>.out`.

The model is a ridge regression that predicts log1p(30-day gain) per
eligible game from the shape of its 14 daily visits: steady log-linear
climb, residual steadiness, one-day-spike share, recent-vs-week level,
launch volume, plus favorites share, session length and age. The fitted
weights live in `weights.json` (trained offline on the 12 public
practice snapshots). Predicted total (visits + predicted gain) ranks
the games.

A platform-drift read sets the list length: the median log growth of
the established games (visits >= 25k) separates viral weeks (drift >
0.05, list 10), normal weeks (drift > -0.01, list 8), quiet weeks
(list 3) and no-breakout weeks (drift < -0.11, empty list). The list
is also capped at how many games the model thinks plausibly reach
50k predicted total, and nothing is picked unless the top game is
predicted to reach 90k.

## Local validation

Leave-one-snapshot-out over the 12 practice snapshots (weights refit
on 11, tested on the held-out one): **mean score 0.614, 8/12 passed
at 0.4, 3/3 no-breakout weeks correct** — vs the plain ridge baseline
at 0.502 / 6/12 / 3/3. On the 13 public examples with the shipped
weights: ex1 scores 1.0000 and every example scores non-zero
(8/12 practice snapshots pass 0.4). Two runs write byte-identical
answers; the slowest test takes ~0.09 s (cap: 2 s).

## Run it

```sh
python3 main.py /input/<id>.in /output/<id>.out
```

With no arguments it reads the first `*.in` file under `/input` and
writes the answer to `/output`.
