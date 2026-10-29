# doomANE

**A 421M decision model plays Freedoom in real time, with every forward pass on the Apple Neural Engine.**
A System 1 planner lets the same small model choose objectives as well as moves: code works out what each
objective would open, and the model picks one. It finishes the first three maps and, at skill 1, the
fourth; at skill 3 it finds the fourth map's whole route and then dies in the fights. This repository has
the code, the data, and an honest account of what helped and what did not.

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
| **MAP04** | MAP04 was held out until a first look on 2026-10-22, and its failures then drove the route fixes of 2026-10-23 to 25, so it is a development map. Generic route rules (a table of Doom's linedef specials, lifts, crushers, headroom, touch-range pickups) let the bot find its whole route: **3/3 at skill 1** (1 game on an ANE server, 2 on GPU servers), and once more inside a campaign on an ANE server. At skill 3 it was **0/79** over 19 batches: the route takes 500–700 s, and one death after the keys ends the run. |
| **Held-out maps** | 0/18 on six held-out maps, the same as the doomLaya v0.3.1 we started from (0/18). With the route rules, from a frozen snapshot on new seeds (eval2): 0/18 again, with as many keys and doors as before, so the rules did not transfer. MAP11 and MAP15 lost real time in all six games there, which makes those games invalid. |
| **Campaigns** | One hour from MAP01, every map from a pistol start (eval2): at skill 3 the bot reached MAP03 and MAP04; at skill 1 MAP03 and MAP05, with no deaths on the way. With weapons, ammo, health and armour carried to the next map as in vanilla Doom (eval3, same seeds): skill 3 reached MAP03 and MAP02, skill 1 MAP05 twice. On 2 seeds per skill, this is within the noise. |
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
  changes. See [System 1 planning](#system-1-planning) below.
- **Route knowledge is generic.** What every line does comes from a table of Doom 2's linedef specials
  taken from the engine's rules. No map name, line number or coordinate is used in the code's logic
  (some comments name the map where a problem was found).

![Milliseconds per decision: 612 with the encoder on the ANE, 276 with the heads too, 206 when one-option questions are skipped](assets/latency-light.svg#gh-light-mode-only)
![Milliseconds per decision: 612 with the encoder on the ANE, 276 with the heads too, 206 when one-option questions are skipped](assets/latency-dark.svg#gh-dark-mode-only)

## System 1 planning

Laya answers every half second from one snapshot of the game, with no plan and no memory. On its own it
flips between route targets: on MAP03 it shuttled between three switches for 15 minutes with the red key
about 5 m away. A small fast model is good at picking from a short list of well-described options, and bad at
working out what a switch three rooms away will do. So the planner (`doom/planner.py`) splits the work:
**code does the search, the model does the choosing.**

- **Code lists the objectives** from the live navigator and the map: each missing key, each unused switch
  or lift, the exit, and exploring. For each it runs what-ifs on a copy of the navigator (key held, door
  open, lift raised or lowered, floor moved) and writes what the objective would newly make reachable,
  what it is on the way to (from a relaxed navigator with every mechanism applied), and its history:
  how often it was chosen, failed or done.
- **Laya picks one** through an ordinary `choice` question on the same `/predict` endpoint and the same
  ANE server. It is asked only on events: no objective, the objective done or failed, keys, doors or floors
  changed, a respawn, or 30 s without progress. That MAP04 game below asked 25 objective questions in
  698 s, against 1,361 decisions at 2 Hz.
- **The objective narrows the 2 Hz route options.** `use_switch` is offered only for its switch and the
  exit only when it is the objective. Fighting, doors, looking and nearby pickups stay free, and every
  command executed is still Laya's answer (the item filter this involves is listed under
  [Rules we kept](#rules-we-kept)).

The first objective question of a winning MAP04 game (skill 1, seed 101), as Laya saw it:

| Option | Laya's probability |
|---|---|
| Use floor switch #883, 22m away; reachable now. Opens: red key (which opens lift #463). On the way to: red key. Not tried yet. | **0.69** |
| Collect the Shotgun (#1), 4m away; reachable now. A weapon not yet owned. Not tried yet. | 0.31 |
| Collect the SuperShotgun (#weapon_27), 25m away; reachable now. A weapon not yet owned. Not tried yet. | 0.005 |
| Use door switch #879, 30m away; reachable now. Opens: nothing new found. Not tried yet. | 0.00 |
| No fixed objective: explore accessible areas for another route. Not tried yet. | 0.00 |

Nothing in the code knows MAP04: the switch numbers and what they open come from the map file and the
linedef table. From there the game's objectives ran through the red key, lift #463 and switches #427,
#540 and #389 to the exit in 698 s.

**What it did.** Zero-shot, Laya's first objective was the first step of the real route on MAP01, MAP02,
MAP03 and MAP04. On the same four seeds of MAP01–03, planner v6 completed 10 of 12 maps, against 7 or 8
of 12 for the setups before it (no planner, a commitment layer, planner v3); the gain from v3 to v6
came from the facts and filters code gives the planner, not from a new question. Asking a local LLM instead (Qwen3 8B
and 27B through MLX, `doom/system2.py`) chose no better: once the options say what each objective opens,
choosing among them is not the hard part. Its limits are those of the code beneath it: the what-ifs are
only as good as the route rules (MAP04 needed new ones), and it cannot win a fight. The design, the
literature behind it and the variants that did not help are in
[docs/research/System 1 planning/notes.md](docs/research/System%201%20planning/notes.md) and the
[lab notebook](docs/LAB_NOTEBOOK.md) (2026-10-19 to 2026-10-21).

## What we learned

### About System 1 as a method

The method: a small, fast model chooses among options that code lists, and a scripted executor carries the
choice out. In short, it works as a fast, on-device chooser whose every decision can be audited, but it
does not make the bot good at Doom. It is only as good as the options it is offered and the actions the
executor can carry out, and on its own it cannot judge, be told or plan.

- **It chooses well, but cannot judge.** Given concrete options it picks sensibly, even zero-shot (the
  first step of the real route on MAP01–04). Yes/no judgements ("making progress?", "pull back?") were at
  chance (AUROC 0.36–0.52), with yes 70–95 % of the time whatever the facts.
- **It reacts to framing.** Option names, wording and order move choices by tens of percent, and names
  weigh more than the conditions written in them (items 3 and 4 below).
- **You cannot tell it things.** Free-text hints changed no command in 463 replays. It responds to the
  option text and its numeric features.
- **Its competence is borrowed.** Most gains came from code: executor fixes, the planner's option lists,
  the route rules. That code was shaped on the development maps and did not transfer: 0/18 on the held-out
  maps twice, with no more keys or doors the second time.
- **The executor's actions set the ceiling.** It can only choose actions that exist. Without a "fall back
  while firing" action, choosing to avoid a fight could not be carried out safely. Skill 1 shows the route
  is solved; skill 3 shows survival is not.
- **Cheap outcome labels teach only short, local choices.** Rollouts labelled 2-second movements cleanly but
  15-second commands mostly with noise, and even the movement gain did not reach full games. Which fight to
  take, and when to leave one, is a longer-horizon choice than single rollouts can label.
- **The audit is worth it.** Because the model only chooses and code only carries out, every run could be
  checked for code overriding the model. That kept the results honest, including the disappointing ones.

Going further needs richer executor actions, or something that learns values over longer horizons (a real
System 2, or training on far more game experience), not more questions or new wording.

### Lessons from the experiments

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
   map-specific in the code's logic, though MAP04's failures shaped those rules, and on six held-out maps
   they gave no measurable gain (eval2). At skill 3 the bot needed close to zero deaths, and did not get there.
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
| A campaign: one game from MAP01 on through the following maps | from `ext/snap/<name>/ext/doomLaya`: `.venv/bin/python ../../doom/repeat_map.py --maps MAP01 --campaign 3600 --seeds 301 --configs planner_ext_safe --evaluation --extra-flags='--carry-inventory'` |

A campaign reaches the held-out maps from MAP05, so `repeat_map.py` plays one only from a frozen snapshot
with `--evaluation`, as it does for held-out maps. ViZDoom starts a new game at every exit, which would
mean a pistol start on every map; `--carry-inventory` hands weapons, ammo, backpack, health and armour on
to the next map as vanilla Doom does (keys and powerups are not carried, and a death still restarts the map
from a pistol start). A small ACS library (`assets/carry_inventory.acs` in doomLaya-dev) does the restore,
and the harness checks every field and stops the run on a mismatch.

Always pass `--configs`: without it `repeat_map.py` plays every config, including the `system2*` ones, which
need a local MLX server (`uv tool install mlx-lm`). Core ML holds the ANE models of two processes at most;
with `--parallel` above 2, the other servers run the same model on the GPU (identical answers on 40 of 40
checks). Game results are from ANE servers unless marked; the scenarios and rollouts used GPU servers.

**Reproducing exact numbers.** `scripts/setup.sh` builds the stack as it stood at the end (2026-10-29: the
stack of 2026-10-25 plus campaign mode and inventory carry-over, which is off unless asked for; eval2 and eval3
differ only in that flag).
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
| `doom/patches/doomLaya-dev.patch` | Everything we changed in doomLaya v0.3.1: route rules, executor fixes, combat facts, inventory carry-over for campaigns, tests |
| `doom/patches/doomLaya-executor-fixes.patch` | The earlier executor changes (fire gate, rocket distance) the MAP01–03 batches up to exec6 ran with |
| `doom/play.py`, `doom/realtime.py`, `benchmarks/client.py` | The first day's baseline on ViZDoom scenarios (`results/doom/basic_*`, `defend_the_center_*`, `health_gathering_*`, `realtime_*`); they need a separate Laya server and are kept for the record |
| `coreml_cache.py` | Compile each Core ML package once (`MLModel(path)` leaks a compiled copy per load) |
| `results/doom/` | Every batch's results (`repeat_<map>_<batch>.json`), scenarios and rollouts |
| `results/doom_heads/` | Outcome labels (`fight-rollouts-v1.jsonl`) and the trained movement residual |
| `docs/WRITEUP.md`, `docs/LAB_NOTEBOOK.md`, [`docs/research/`](docs/research/README.md) | The summary, the dated record, and the literature, repository and player-guide notes |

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
- **Rocket gate:** the executor does not fire the rocket launcher at a target closer than 5.5 m (4 m in
  every game batch before `cm1`), and the weapon question then says the rocket launcher cannot hit.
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
- Most results are from development seeds and maps; two held-out evaluations found no completions.
- The second held-out evaluation and the campaigns (eval2, eval3) ran on one ANE server, one game at a time;
  the stack lost real time on MAP11 and MAP15, so those maps have no valid held-out result.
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

**Compared with game AI.** The design is close to what shooters already use for their enemies. Behaviour
trees and state machines correspond to our executor. A utility AI, which scores every option and picks the
best, corresponds to System 1. Planners over actions with preconditions and effects (GOAP in F.E.A.R., HTN
in Killzone 2 and Horizon) correspond to the objective planner and route rules. The difference is the
scorer: a learned 421M model instead of hand-tuned curves. That makes the main lesson familiar from game
development: the scorer picks only among what the authored layer anticipated.

The job is different, though:
- **Enemies don't need to win.** Doom's own monsters walk toward the player and attack on a random roll,
  and modern enemies are built to be fun to beat. This agent has to win at skill 3, outnumbered, with
  almost no deaths.
- **Enemies don't do levels.** They never find keys or work out which switch opens which door in an
  unknown map. That part is ours alone, and it is the part that did not transfer to held-out maps.
- **Shooter enemies get cover for free.** "Fall back to cover while firing" is one node in a behaviour
  tree, because designers mark the cover points by hand. Our missing fall-back action is the same gap: a
  motor skill plus map annotations, not a smarter chooser.

The agents that do play as the player either lean on authored help or on far more training: deathmatch
bots use waypoint graphs and scripted aim; the ViZDoom competition agents (2016–17) learned deathmatch
from pixels with reinforcement learning but did not finish campaign maps; studios' playtesting agents mix
scripted navigation with learned control; and GT Sophy beat top Gran Turismo drivers after a very large
amount of RL experience in one well-defined task.

## Credits and licence

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Built on doomLaya and Laya (Apache-2.0),
ModernBERT (Apache-2.0), ViZDoom (MIT) and Freedoom (BSD-3-Clause). None of their code or weights is
bundled; the animation shows Freedoom graphics (see [LICENSES/Freedoom.txt](LICENSES/Freedoom.txt)). This is an
independent experiment, not an official Laya, doomLaya or Jev release. To cite it, see
[CITATION.cff](CITATION.cff).
