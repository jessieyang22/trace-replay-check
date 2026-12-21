# trace-replay-check

How well does a recorded agent run replay as a test, and what breaks it?

I replayed 1,980 public agent traces from tau-bench (Sierra's customer-service agent benchmark) call by call against different versions of the world the agent was talking to. Against a copy of the world as it was when the traces were recorded, 99.9% of tool calls give back the same output the agent saw. Against today's version of the same benchmark, where the only data change is one renamed address field (`province` to `state`, January 16, 2025), 84.7% of traces break, most of them at the second tool call. Against a hand-written fixture that holds only the records in the reference solution, 51.3% of traces break, because agents look up orders, reservations, and flights the reference path never touches.

## Why this exists

[Hue](https://hue.run/) (YC Fall 2026, San Francisco) builds simulated, stateful copies of the apps an agent connects to, so teams can test agents against realistic data. One way it fills those worlds is from real runs. Per its [YC page](https://www.ycombinator.com/companies/hue), "Hue uses agent traces to recreate the world state during a real run, so failures can be reproduced and fixes verified." The same page says sandbox tenants often start empty and mocked APIs aren't representative.

This repo puts numbers on those two claims with public data. It measures how much a trace depends on the world it ran in, and how fast a replay goes bad when that world is thinner or a little different.

## Data

- Traces: the four `historical_trajectories` files in [sierra-research/tau-bench](https://github.com/sierra-research/tau-bench) (MIT license), 1,980 runs total. That's GPT-4o and Claude 3.5 Sonnet (new) on the retail and airline domains, 4 or 8 trials per task. `fetch_data.sh` downloads them at a pinned commit.
- Worlds: tau-bench's tool code and JSON databases, copied into `worlds/` at two commits.
  - `worlds/trace_time` is commit `7362a17` (November 22, 2024), the commit that added the traces.
  - `worlds/current` is commit `59a200c` (current main). The data difference is the `province` to `state` rename in user addresses (commit `404f33e`).

## What I built

`replay.py` takes every trace and re-runs each recorded tool call, in order, with the recorded arguments, against four worlds.

| World | What it holds |
|---|---|
| trace_time_full | The full database at the commit the traces came from |
| current_full | The full database at current main |
| user_slice | Only the task's user, all of that user's orders or reservations, and the products or flights they point to |
| gold_slice | Only the records named in the task's reference actions, plus the products or flights those records point to |

A call diverges when the replayed output differs from what the agent saw. After the first divergence the rest of the trace stops being a valid test, since the agent would have been reacting to different data. The script also re-scores each full replay with tau-bench's grader and checks it against the recorded reward.

Two things I had to get right for the replay to work. Tool results are paired with the message right after each call, because call ids are not unique in these files (every Sonnet call has id `"0"`). And Python 3.10+ prints `Cls.invoke()` in TypeErrors where the original run printed `invoke()`, so that one prefix is normalized before comparing.

## Results

| Number | Value |
|---|---|
| `pooled.trace_time_full_calls_matching_pct` | 99.9% |
| `pooled.trace_time_full_traces_with_divergence_pct` | 0.2% |
| `pooled.reward_reproduced_pct` | 99.8% |
| `pooled.current_full_traces_with_divergence_pct` | 84.7% |
| `pooled.current_full_calls_matching_pct` | 88.0% |
| `pooled.gold_slice_traces_with_divergence_pct` | 51.3% |
| `pooled.user_slice_traces_with_divergence_pct` | 20.1% |
| `pooled.passes_that_fail_current_grader_pct` | 9.3% |
| `pooled.tasks_mixed_outcome_pct` | 52.7% |
| `pooled.traces` | 1,980 |

Share of traces with at least one diverged call, by model and domain.

| Model, domain | Traces | Trace-time world | Current world | User slice | Gold slice |
|---|---|---|---|---|---|
| GPT-4o, retail | 460 | 0.0% | 84.6% | 23.0% | 43.9% |
| Sonnet 3.5, retail | 920 | 0.0% | 89.7% | 9.1% | 45.4% |
| GPT-4o, airline | 200 | 0.5% | 60.0% | 30.5% | 55.0% |
| Sonnet 3.5, airline | 400 | 0.5% | 85.8% | 36.8% | 71.2% |

What the data shows.

1. **State-preserving replay works.** With the trace-time world, 3 of 1,980 traces diverge at all (all airline), and the replayed grade matches the recorded reward for 99.8% of runs. The traces carry enough to rebuild the run.
2. **A small schema change breaks most traces.** One renamed field changes the output of every user lookup. In retail the agent looks the user up at call 2 in most runs, so the median trace breaks there. Only 88.0% of calls still match, but 84.7% of traces have at least one broken call. Replays need the world pinned to the version the run saw.
3. **Fixtures written from the reference answer miss what agents look at.** Seeding only the records in the reference solution breaks 51.3% of traces. The first broken call is almost always a lookup outside the reference path. In retail that's `get_order_details` (478 traces) and `list_all_product_types` (142). In airline it's `get_reservation_details` (275), `search_direct_flight` (83), and `search_onestop_flight` (37). Seeding the user's full account history cuts the break rate to 20.1%.
4. **The grader moved too.** These traces were graded before tau-bench commit `718ffa1` (November 10, 2024), which started checking the database for tasks that also require an answer in the chat. Under today's grader, 9.3% of the recorded passes would fail. Their final database differs from the reference even though the agent said the right number.
5. **Reruns flip.** For 52.7% of task and model pairs, the same model both passed and failed the same task across trials. One recorded run is a weak test on its own.

Per-run numbers are in `results/summary.json`. Every trace, with its first diverged call in each world, is in `results/per_trace.csv`.

## How to run

```
sh fetch_data.sh                      # about 50 MB of public traces
python3 -m venv .venv && .venv/bin/pip install pytest
.venv/bin/python replay.py            # about 8 minutes, writes results/
.venv/bin/python -m pytest -q tests   # unit tests plus a README-vs-results check
```

`tests/test_readme_numbers.py` fails if any percentage in this README is not in `results/summary.json`, or if the results table above drifts from it.

## Limits

- This replays recorded calls with recorded arguments. It shows where a replay stops being valid. It does not show what the agent would have done next in the thinner world, since that needs a live model.
- tau-bench's worlds are small JSON databases with deterministic tools. Real SaaS apps have pagination, rate limits, and IDs made at write time, which would make naive replay break more often.
- "Gold slice" is one reasonable way to hand-write a fixture. A person writing tests might seed more or less than that.
- 3 airline traces diverge even in the trace-time world. In those, a `book_reservation` call gives a different payment result on replay, and I didn't chase it further.

## License

My code is MIT. The files in `worlds/` and `vendor/` are copied from tau-bench, which is MIT licensed (see `worlds/TAU_BENCH_LICENSE`).
