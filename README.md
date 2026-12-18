# Kaggle Gaming Agent

Work on Kaggle's [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent)
competition: one offline agent plays 32 browser games, 10 minutes each, from
screenshots and a short brief. The games keep running while it thinks, and 28
of the 32 are hidden.

**Status:** local setup works, a public baseline is in place as a reference, and my own agent is at version 3
(an actor and a coach). It has only been run against a stand-in model so far, not a real one.

## Setup

You need [uv](https://docs.astral.sh/uv/), Linux x86-64, Kaggle API credentials,
and to have accepted the competition rules.

```bash
uv sync
scripts/setup_data.sh    # about 350 MB to download, about 2 GB on disk
```

The competition files are not in this repo because the rules forbid sharing
them with non-participants. The script downloads and checks them,
and copies the bundled browser to `~/.cache/kaggle-gaming-agent`.

## Play a game

```bash
scripts/play.sh --game off_line --agent submission/agent.py --minutes 1
scripts/play.sh --games all --agent submission/agent.py
```

Sample games: `asteroid_capitalist`, `blarglike`, `cavebots`, `off_line`.
Each run saves a video and a step log under `runs/`. Local runs report no score:
the dataset does not include the score readers.

## My agent

[agents/realtime.py](agents/realtime.py) is my own agent, built up one layer at a time from the baseline's ideas:

1. The model is asked on a second thread, so the agent answers the game every 0.2 s without waiting.
2. Each question lists the last five commands played, and says so when the screen has not changed.
3. A slower second question, the coach, writes a plan every 15 s that is shown to the first.

To try it without a GPU, run the stand-in model in one terminal and a game in another:

```bash
uv run python baseline/fake_model.py
scripts/play.sh --game off_line --agent agents/realtime.py --minutes 1
```

The stand-in always gives the same answers, so this shows the agent's machinery working, not how well it plays.
`agents/still.py` and `agents/qwen.py` are earlier experiments.

## Baseline

[baseline/](baseline/README.md) holds a copy of a strong public notebook, cut into readable files, with credits to its
authors. My own agents are measured against it.
