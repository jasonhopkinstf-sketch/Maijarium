# Maijarium

Put AI agents with goals, red lines and resources in a room, let a referee run the rounds, and watch what happens. Then do it again twenty times, because one run is a story and many runs show patterns.

The engine is generic. A **scenario pack** describes the actors, the issues on the table and the rules. Politics is the first pack; a company board, a family or a market would be others.

Results are explorations of how things *could* go, not predictions.

## How it works

- **Actors** each have a character sheet: goals, red lines, resources, what they know, who they will and won't work with, and a stance on every issue (preferred option, acceptable options, how much it matters, whether it's a red line). Each actor is a Claude agent that sees its own sheet and the public state of play.
- **Rounds.** Each round the referee draws an event (a poll, a snub, a lobbying push), sets the scene, then every actor takes a turn in random order: send messages, accept or reject proposals on the table, table a new deal, or walk away.
- **The referee's rules are code, not model judgement**, so they are the same every run: the seat maths for a confidence vote, red lines, firm rule-outs, and the ledger of who won and who gave up what. The referee agent only narrates and applies pressure.
- **A deal forms** when everyone named in it (members, support partners, abstainers) has signed and it passes the rules. If no deal forms by the last round, the pack's fallback applies (for NZ: a second election).

## The first pack: NZ coalition talks, December 2026

`scenarios/nz-coalition-2026/` has:

- `scenario.yaml`: the setting, rules (130 seats, confidence needs more votes for than against), an eight-step timeline to 12 January, and random events.
- `issues.yaml`: 17 issues with fixed options, from new taxes and Paris to the Māori seats and who is Foreign Minister.
- `parties/*.yaml`: a policy-level brief for each of the seven parties, all built the same way from manifestos, policy pages, voting records and recent news. Every line is marked `verified`, `unverified` or `inferred`, with sources. `docs/party-brief-template.yaml` is the template.

Run with `--verified-only` to drop inferred stances and leader-style notes and see how much they drive the result.

## Running it

Needs Python 3.11+.

```bash
pip install -e .
```

Free plumbing check, with simple rule-based players instead of Claude:

```bash
python -m maijarium run scenarios/nz-coalition-2026 --stub --runs 20
```

With Claude as the players, sign in once (opens a browser) or set an API key:

```bash
ant auth login
```

```bash
export ANTHROPIC_API_KEY=...
```

then:

```bash
python -m maijarium run scenarios/nz-coalition-2026 --runs 1
python -m maijarium run scenarios/nz-coalition-2026 --runs 20 --parallel 4
```

Output goes to `runs/<scenario>-<time>/`: a readable transcript per run (`run-001.md`), the raw record (`run-001.json`), and `summary.md` with how often each outcome happened, where each party ended up, which options made it into deals, and what each party most often gave up.

Useful flags: `--model` (default `claude-opus-5-5`), `--referee-model`, `--effort low|medium|high`, `--verified-only`, `--soft-rule-outs`, `--soft-red-lines`, `--seed`.

Each batch also writes `results.json`: the summary, a line per run (outcome, the government formed, its terms) and the names of the parties and issues, so another app can show it without the pack.

### Cost

Each actor turn is one Claude call with a cached system prompt of about 10,000 tokens (the party's full brief). A run is up to 8 rounds of 7 actors plus the referee (`--rounds 2..20` changes that; the estimate scales with it). The CLI prints an upper-bound estimate before it starts and the real cost when it ends (`maijarium/cost.py`). Upper bounds at medium effort: 5 runs about $0.40 on Haiku 5.5, $8 on Sonnet 5.5 and $17 on Opus 5.5; 20 runs about $1.70, $33 and $66.

## Running on GitHub, and from Maijel

`.github/workflows/run.yml` runs a batch on GitHub's machines with the `ANTHROPIC_API_KEY` repository secret, then publishes the batch to the `results` branch:

- `index.json`: one line per batch, newest first.
- `runs/<id>/results.json`, `summary.md` and `run-NNN.md` transcripts.

Start it from the Actions tab (Run Maijarium, Run workflow: model, runs 1 to 20, rounds 2 to 20, effort), or from the Maijarium page in Maijel, which starts the same workflow and reads the `results` branch back. The raw per-turn records stay as an Actions artifact for 30 days.

### Rounds

The pack's timeline has 8 steps from Wed 16 Dec to Tue 12 Jan. With another round count (`--rounds`), the rounds are spread evenly over the pack's `calendar` (16 Dec to 12 Jan), and each milestone (ACT's 20 December deadline, Christmas, Parliament by 14 January) is shown on the round that falls on its date, or on the first round after it as "since Sun 20 Dec: ...".

### Watching the talks live (0.3.0)

While a batch runs, the CLI rewrites `out/<id>/live/seed-NNN.json` after every turn, and the workflow pushes that folder every 10 seconds to the branch `live-<run id>` (one commit, force-pushed). Each file holds, round by round: the scene, what each party said and to whom, its private aim, its answers and any proposal it tabled, the referee's rulings (proposals not tabled and why, acceptances refused on red lines, answers to proposals no longer on the table, walk-outs, a government formed), and a standing of every open proposal. The "closest deal" is the valid open proposal with the largest share of its seats already signed, and that share (100 once a government forms) is the closeness meter Maijel draws round by round, with each party's stance toward that deal.

When the batch ends the same files go to `runs/<id>/live/` on the `results` branch, for replay, and the live branch is deleted. `tools/backfill_live.py` and the "Backfill replays" workflow build the same files for batches that ran before 0.3.0, from their raw records (free; it calls no model).

A push whose commit message contains `[live-stub]` tests all this with the free stub, slowed to one second a turn; its results are not published.

## Secrets

No keys or tokens live in this repo. The SDK reads `ANTHROPIC_API_KEY` or your `ant auth login` profile from your machine. For a GitHub Actions run, add `ANTHROPIC_API_KEY` as a repository secret. `.env` and `runs/` are git-ignored.

## Tests

```bash
pytest
```

The tests use the stub players and a fake Claude client, so they need no key and cost nothing.

## Adding a pack

Copy `scenarios/nz-coalition-2026/`, change `scenario.yaml` (`actors.weight_field` says what an actor's weight is: seats, shares, votes), write the issues and one sheet per actor following the template.
