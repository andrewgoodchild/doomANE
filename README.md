# doomANE

**A 421M decision model plays Freedoom in real time, with every forward pass on the Apple Neural Engine.**
It finishes the first three maps and, at skill 1, the fourth; at skill 3 it finds the fourth map's whole
route and then dies in the fights. This repository has the code, the data, and an honest account of what
helped and what did not.

![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Neural%20Engine-555?logo=apple)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Core ML](https://img.shields.io/badge/Core%20ML-coremltools%209-0A84FF)
![Licence](https://img.shields.io/badge/licence-Apache--2.0-green)
![Status](https://img.shields.io/badge/status-research%2C%20parked-lightgrey)

![Laya fighting through Freedoom MAP03 on the Neural Engine](assets/hero-map03.gif)

*Freedoom MAP03, skill 3, real time: a win with no deaths in 319 s. The panel shows
the command the model chose, its probability for every command, the weapon and movement it picked, and
the decision latency. Nothing on the panel is chosen by code.*

## Results in short

![Completion rates: MAP01 10/10, MAP02 8/10, MAP03 4/10, MAP04 3/3 at skill 1 but 0/79 at skill 3, held-out maps 0/18](assets/completions-light.svg#gh-light-mode-only)
![Completion rates: MAP01 10/10, MAP02 8/10, MAP03 4/10, MAP04 3/3 at skill 1 but 0/79 at skill 3, held-out maps 0/18](assets/completions-dark.svg#gh-dark-mode-only)

| | |
|---|---|
| **Speed** | The whole decision (encoder and question heads) runs on the Neural Engine: a median of about 110–140 ms per decision in play, against about 420 ms with only the encoder there. Real time holds at 35 tics per second with 2 games on the ANE, and with 7 at once when 5 of them use identical GPU servers. |
| **Maps** | In one batch (exec5) at skill 3, in real time, with every death restarting the map from a pistol start: MAP01 10/10, MAP02 8/10, MAP03 4/10. MAP03 is noisy: 13/25 pooled over planner v6 batches, 16/51 over the later stacks. |
| **MAP04** | MAP04 was held out until a first look on 2026-10-22, and its failures then drove the route fixes of 2026-10-23 to 25, so it is a development map. Generic route rules (a table of Doom's linedef specials, lifts, crushers, headroom, touch-range pickups) let the bot find its whole route: **3/3 at skill 1** (1 game on an ANE server, 2 on GPU servers). At skill 3 it was **0/79** over 19 batches: the route takes 500–700 s, and one death after the keys ends the run. |
| **Held-out maps** | 0/18 on six held-out maps, the same as the doomLaya v0.3.1 we started from (0/18). This was before the route rules, which have not been tried on a held-out map. |
| **Where it stopped** | Fighting. Every lever on the decision side was tested and came up flat (see below). |

The full story is in [docs/WRITEUP.md](docs/WRITEUP.md), and every batch, table and dead end is in the
[lab notebook](docs/LAB_NOTEBOOK.md).

## How it works

```mermaid
flowchart LR
    G["ViZDoom<br/>Freedoom 2, 35 tics/s"] -->|engine state| T["Code: state as text<br/>+ typed questions"]
    P["System 1 planner<br/>objectives + what-ifs"] -->|objective| T
    T -->|"~2 decisions/s"| M["Laya 421M<br/>encoder + 8 question heads<br/><b>Apple Neural Engine</b>"]
    M -->|"command, target,<br/>weapon, movement"| E["Executor<br/>route, aim, buttons"]
    E -->|buttons| G
    M -.->|"objective choice"| P
```

- **The model chooses; code executes.** Code turns the game into text (health, ammo, enemies in view,
  reachable items, mechanisms) and asks typed questions: which command, which enemy or item, which
  weapon, which movement. Laya answers. The executor routes, aims and presses buttons for the chosen
  command, and never picks a target, a weapon or an exit itself. `tools/check_authority.py` audits every
  run, and a completion counts only if the run passes it.
- **Laya** is the doomLaya v0.3.1 fine-tune of Laya (ModernBERT-large, 421M): one shared encoder, eight
  question heads and small numeric residuals. Here the encoder is one multifunction Core ML package (seven
  sequence lengths, 0.76 GB) and the heads are Core ML too, all on the ANE.
- **A System 1 planner** lists the objectives reachable now (keys, switches, lifts, the exit), with code
  what-ifs of what each opens two steps ahead. Laya picks one through the same API, only when something
  changes.
- **Route knowledge is generic.** What every line does comes from a table of Doom 2's linedef specials
  taken from the engine's rules. No map name, line number or coordinate is used in the code's logic
  (some comments name the map where a problem was found).

![Milliseconds per decision: 612 with the encoder on the ANE, 276 with the heads too, 206 when one-option questions are skipped](assets/latency-light.svg#gh-light-mode-only)
![Milliseconds per decision: 612 with the encoder on the ANE, 276 with the heads too, 206 when one-option questions are skipped](assets/latency-dark.svg#gh-dark-mode-only)

## What we learned

1. **Speed is the easy part.** A 421M encoder on the ANE answers in real time. A game asks about two
   decisions a second, so a server is busy only about a quarter of the time.
2. **Single runs mislead.** One different decision sends a run down another path: the same seed gave 0,
   6 and 4 deaths on repeats, and variants that differed in 2 of 2,206 decisions swapped a win for a
   timeout. Compare variants on several seeds in the same session, or on paired replays.
3. **Wording is a weapon.** "Ammo: N" against "Shots left: N" moved choices that cannot hit from 0 to 35
   in 200 replayed questions. Melee options that listed ammo made the bot chainsaw an imp on a ledge for
   130 s. The heads were trained on one wording, so test a new one offline before playing it.
4. **The numeric residuals often decide, not the language model.** A small MLP on top of Laya changes the
   command in 21–50 % of decisions, and once looped the bot for ten minutes between switches.
5. **Generic route rules work; survival does not.** Generic rules found MAP04's whole route with nothing
   map-specific in the code's logic, though MAP04's failures shaped those rules, and they are untested on
   held-out maps. At skill 3 the bot needed close to zero deaths, and did not get there.
6. **The decision layer is not where the fights are lost.** Replaying saved states 10–25 s before deaths:
   - a movement head trained on rollout outcomes from 7,056 states beat the original on validation
     (regret 1.92 at its best epoch, chosen on that set, vs 2.24) and in short scenarios from the same
     runs (18 → 13 deaths, not significant: 9 vs 4 differing states), but not in full games;
   - forcing each alternative command showed none beating Laya's beyond the noise: the same command
     replayed changes the outcome in 21 % of states;
   - Qwen 8B and 27B as the planner did no better than Laya;
   - open decision models with no Doom training (OpenDecider nano and 4B) did worse than the Doom-trained
     Laya on the same questions.
7. **Work offline first and decide before the batch.** The fastest progress came from replaying logged
   questions, rolling out saved engine states, and writing down beforehand what result continues an
   experiment and what stops it.

## Quick start

**You need:** an Apple Silicon Mac (any Mac with a Neural Engine should run it; older chips more slowly), macOS with Xcode command line tools, [uv](https://docs.astral.sh/uv/), and
`brew install uv ffmpeg cmake boost sdl2 openal-soft`. About 20 GB of disk: 13 GB for doomLaya's checkpoint
bundle, 2.3 GB of Core ML packages, 1 GB of Python environment.

```bash
git clone https://github.com/andrewgoodchild/doomANE.git && cd doomANE
scripts/setup.sh        # doomLaya v0.3.1 + our patch, venv, patched ViZDoom, checkpoints, Core ML export, tests
```

**Play a map** (starts an ANE model server, plays, verifies the run and audits authority):

```bash
cd ext/doomLaya-dev
.venv/bin/python ../../doom/repeat_map.py --maps MAP01 --seeds 54 --configs planner_ext_safe --suffix demo
```

The run directory (`ext/doomLaya/runs/<time>_repeat-...`) holds `video.mp4` with the panel above,
`decisions.jsonl` (every question, answer and probability), `events.jsonl`, `telemetry.jsonl` and
`summary.json`; the result row goes to `results/doom/repeat_map01_demo.json`.

**More:**

| Task | Command (from `ext/doomLaya-dev`) |
|---|---|
| Several seeds, several games at once | `.venv/bin/python ../../doom/repeat_map.py --maps MAP03 --seeds 1 2 3 4 --configs planner_ext_safe --parallel 4 --ane-servers 2` |
| Short scenarios from saved fight states (runs played with `--extra-flags='--fight-states'`) | `.venv/bin/python ../../doom/scenarios.py --runs runs/<run> --configs planner_ext_safe --seconds 15 --out out.jsonl` |
| Movement rollouts for training labels | `.venv/bin/python ../../doom/fight_rollouts.py runs/<run> --before-death 10 --out labels.jsonl`, then `.venv/bin/python training/finetune_combat_movement.py` |
| Static route check of a map | `.venv/bin/python ../../doom/route_solver.py MAP04 --extended --diagnose` |
| Freeze the stack for an evaluation | `doom/snapshot_stack.sh <name>` (from the repository root) |

Always pass `--configs`: without it `repeat_map.py` plays every config, including the `system2*` ones, which
need a local MLX server (`uv tool install mlx-lm`). Core ML holds the ANE models of two processes at most;
with `--parallel` above 2, the other servers run the same model on the GPU (identical answers on 40 of 40
checks). Game results are from ANE servers unless marked; the scenarios and rollouts used GPU servers.

**Reproducing exact numbers.** `scripts/setup.sh` builds the stack as it stood at the end (2026-10-25).
Earlier batches ran on earlier states of the code: the MAP01–03 batches up to exec6 ran in `ext/doomLaya`
with the executor changes of `doom/patches/doomLaya-executor-fixes.patch` (rockets held inside 4 m, later
5.5 m), and later batches on intermediate states of `doomLaya-dev.patch`. Each run directory keeps the
exact source it ran (`source/` and the hashes in `config.json`); the run directories themselves (videos
included) are not in this repository.

## Repository layout

| Path | What |
|---|---|
| `doom/ane_doomlaya.py` | doomLaya's model server with the encoder and heads on the Neural Engine |
| `doom/export_doom_encoder.py`, `merge_doom_encoder.py`, `export_doom_heads.py`, `coreml_convert.py` | Core ML export and the multifunction encoder package |
| `doom/planner.py`, `doom/system2.py` | The System 1 objective planner; the optional local LLM planner (MLX) |
| `doom/repeat_map.py`, `doom/scenarios.py`, `doom/fight_rollouts.py` | Batches of games, scenarios from saved states, outcome rollouts |
| `doom/route_solver.py`, `doom/oblige_maps.py`, `doom/map_split.json` | Static route checks, generated Obsidian maps, the development / held-out split |
| `doom/patches/doomLaya-dev.patch` | Everything we changed in doomLaya v0.3.1: route rules, executor fixes, combat facts, tests |
| `doom/patches/doomLaya-executor-fixes.patch` | The earlier executor changes (fire gate, rocket distance) the MAP01–03 batches up to exec6 ran with |
| `doom/play.py`, `doom/realtime.py`, `benchmarks/client.py` | The first day's baseline on ViZDoom scenarios (`results/doom/basic_*`, `defend_the_center_*`, `health_gathering_*`, `realtime_*`); they need a separate Laya server and are kept for the record |
| `coreml_cache.py` | Compile each Core ML package once (`MLModel(path)` leaks a compiled copy per load) |
| `results/doom/` | Every batch's results (`repeat_<map>_<batch>.json`), scenarios and rollouts |
| `results/doom_heads/` | Outcome labels (`fight-rollouts-v1.jsonl`) and the trained movement residual |
| `docs/WRITEUP.md`, `docs/LAB_NOTEBOOK.md`, `docs/research/` | The summary, the dated record, and the literature and repository surveys |

## Rules we kept

- **Authority:** the model chooses the command, target, weapon and movement; the executor carries them out.
  An API error is never replaced by a heuristic. Diagnostics that break this rule (a forced hold, forced
  commands for labels) are marked and never reported as results.
- **Real time:** wall and game time agree within 5 %.
- **Held-out maps** (odd Freedoom maps from MAP05, MAP31–32, and an Obsidian set) are played only by a
  frozen snapshot, and their results are never used for fixes.
- **No hosted model** is in the decision loop or produces training data. Labels come from game outcomes,
  except the `memory` config's command residual, which was trained on a hand-written rule (take a
  reachable key when no enemy is in view).

Where code still decides, and where we broke a rule:

- **Crusher safety** (`--crusher-safety`, in `planner_ext_safe`): when a crusher is closing on the player,
  the executor moves it out from under, or brakes short, whatever movement the model chose, and the
  authority audit accepts those ticks only with that flag on. A motor reflex, like a hand pulled from a
  stove, but code-chosen movement all the same.
- **Rocket gate:** the executor does not fire the rocket launcher at a target closer than 5.5 m (4 m before
  2026-10-25), and the weapon question then says the rocket launcher cannot hit.
- **Item options:** while it pursues an objective, the planner offers keys, the objective's own item, new
  weapons within 15 m, health when below 50 and other items within 6 m, and sets aside for 60 s an item it
  did not get closer to in 15 s. Code thus decides which items are
  worth offering; the model chooses among them.
- **Commitment** (configs `commit`, `resume*`, MAP01–03 batches of 2026-10-19 only): the server could keep
  Laya's previous command or target over a new one within a margin. The client sees the kept answer as
  the model's, so the audit cannot see these overrides. The headline batches do not use these configs.
- **MAP04** was the held-out map of the first held-out look (holdout1, 2026-10-22), and its failures were
  then used for fixes. From 2026-10-23 it is a development map, and the held-out set is MAP05 onwards.

## Limitations

- The state is built from engine internals, not pixels: perception is perfect, and the route rules know
  the whole map, like a full automap that also says what every line does.
- Most results are from development seeds and maps; the held-out evaluation found no completions.
- The bot does not use jumping or crouching, and aims vertically automatically (ViZDoom's default).
- Every number is from one machine (an Apple Silicon Mac, macOS 27).

## Related work

- [azalio/doomLaya](https://github.com/azalio/doomLaya): the Laya fine-tune and controller this builds on.
- [dexmac221/doomGemma](https://github.com/dexmac221/doomGemma): Laya against LoRA-tuned Gemma on the
  same data; [dexmac221/system-switch](https://github.com/dexmac221/system-switch): when a fast model
  should hand over to a reasoner.
- [dylanbstorey/laya-doom](https://github.com/dylanbstorey/laya-doom): Laya in a real-time loop on Apple
  Silicon (GPU).
- [mizorewww/laya-coreml](https://github.com/mizorewww/laya-coreml): Laya on Core ML and the ANE for
  general decisions.
- TypeSafe's Jev × Doom demo, which started the genre.

## Credits and licence

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Built on doomLaya and Laya (Apache-2.0),
ModernBERT (Apache-2.0), ViZDoom (MIT) and Freedoom (BSD-3-Clause). None of their code or weights is
bundled; the animation shows Freedoom graphics (see [LICENSES/Freedoom.txt](LICENSES/Freedoom.txt)). This is an
independent experiment, not an official Laya, doomLaya or Jev release. To cite it, see
[CITATION.cff](CITATION.cff).
