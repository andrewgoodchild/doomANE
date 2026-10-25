# Laya plays Doom from the Neural Engine: write-up (2026-10-25)

A summary of the Doom work in this repo, from 2026-10-18 to 2026-10-25. The lab notebook with every
batch, table and dead end is `docs/LAB_NOTEBOOK.md`; this file says what was built, what it achieved, what we learned
and where it stopped.

## Goal and setup

Play Freedoom 2 in real time with a small typed decision model ("System 1") running on the Apple
Neural Engine, Jev-style: code turns the game into text and typed questions, the model answers, code
executes. The model must choose; code may not.

- **Model:** Laya (421M), as fine-tuned for Freedoom by `azalio/doomLaya` v0.3.1: one shared encoder,
  eight question heads (command, enemy, item, switch, movement, weapon, combat, look) and small numeric
  residuals.
- **On the Neural Engine:** the encoder (one multifunction Core ML package, 128–640 tokens) and the
  2-layer heads. Server median about 110–140 ms per decision, against about 420 ms with the encoder alone
  on the ANE and about 380 ms for doomLaya's published MPS runs.
- **Around the model:** doomLaya's navigator, aim and executor; our patches (`doom/patches/`); a
  System 1 objective planner (`doom/planner.py`); an optional local System 2 (Qwen3 through MLX).
- **Authority boundary:** the model picks the command, target, weapon and movement; the executor only
  carries it out. `tools/check_authority.py` audits every run, and only valid, audited completions count.
- **Rules of play:** skill 3, real time (wall and game time within 5 %), 20 minutes per map, a death
  restarts the map from a pistol start. No hosted model sees game states.

## Results

| Map | Result | Notes |
|---|---|---|
| MAP01 | about 10/10 | reliable since the planner (v6) |
| MAP02 | 8/10 (exec5), 3/3 (latest) | sensitive to weapon wording; 0/2 on two seeds with `--combat-facts` |
| MAP03 | about 35–50 % | 13/25 pooled for planner v6; 7/20 with the new fire gate; 1/3 latest |
| MAP04 (development since 2026-10-23) | **0/76 at skill 3; 3/3 at skill 1** | route works end to end; deaths end the run |
| Held-out MAP05–15 (heldout1) | 0/18, as is clean doomLaya v0.3.1 (0/18) | nobody gets past the first key or two |

Route knowledge, measured statically with `doom/route_solver.py` (keys, generic linedef specials, lifts
both ways, no monsters): 12 of 17 Freedoom development maps and 8 of 10 Obsidian development maps solve
from the start.

**Speed was solved on day one; play was not.** The Neural Engine is fast enough for real time at
about 2 decisions per second with two subrequests each. It is busy only a few percent of the time.

## What worked

1. **Moving everything on the hot path to the ANE.** The encoder plus heads on the ANE, a merged
   multifunction package (5.3 → 0.76 GB) and skipping one-option questions brought a decision from
   612 ms to about 206 ms in-process. `coreml_cache.py` stopped a leak of temp model copies (about 300 GB
   in three days).
2. **Fixing executor and model traps, not the model.** Most failures on MAP01–03 were the executor and
   Laya trapping each other: door/lift ping-pong, pressing a switch from behind, a no-progress
   watchdog, commitment margins. These took MAP01–03 from about 7/12 to 10/12.
3. **A System 1 planner over code-listed objectives.** Code lists the reachable objectives, with
   what-ifs of what each opens two steps ahead; Laya picks one on events. Zero-shot it picks the first
   step of the real route on MAP01–03 and MAP04.
4. **Generic route knowledge instead of per-map fixes.** A table of vanilla linedef specials, headroom,
   crushers, lifts called from either floor, touch-range pickups and prerequisite chaining. With these
   the whole MAP04 route connects, and the bot completes it at skill 1.
5. **Rewording options, checked offline first.** Laya follows an option's name and wording more than its
   conditions. Replaying logged questions with a new wording before any game caught regressions that
   whole-game batches had misattributed (the weapon text: 161/200 choices that cannot hit before a fix,
   2/200 after).
6. **Labels from the game itself.** Saved engine states plus deterministic rollouts give outcome labels
   for any choice, with no human data and no hosted model. A movement head trained on 7,056 such labels
   beat the original on validation regret (1.92 vs 2.24).
7. **Faster experiments.** Parallel games (2 ANE servers plus identical GPU servers), short scenarios
   from saved states, stall cut-offs and pre-registered decision rules turned day-long batches into
   hours.

## What did not work

- **Zero-shot yes/no judgement questions.** Making progress? Pull back to heal? Keep going? Laya answered
  at chance (AUROC 0.36–0.52) and said yes 70–95 % of the time regardless of the facts.
- **Free-text hints to the command head.** "Hidden areas opened nearby…" changed no command decision in
  463 replays: the head reads its own projection of the state and a numeric residual.
- **Avoidance without a safe executor.** A fight/back-off/heal question worked as a decision, but
  `retreat` walks backwards without firing, and runs with back-off died more.
- **Forced holds, healing detours, extra planner versions (v7, v8), always-run, combat facts in the
  movement question.** None of these beat the baseline in games, and several were worse.
- **An outcome-trained movement head in games.** In scenarios it cut deaths 18 → 13 on 44 pre-death
  states. In five full MAP04 games deaths were unchanged (28, as before). The scenarios start inside
  fights that are already being lost; which fights to take, and when to break off, is a command choice.

## Lessons

1. **Single runs mislead.** Trajectories are chaotic: one different decision, or a different decision
   time, sends a run down another path. The same seed gave 0, 6 and 4 deaths on repeats. Variants that
   differ in 2 of 2,206 decisions swapped wins and timeouts. Rank variants on several seeds in the same
   session, or on paired offline replays and scenarios.
2. **The numeric residuals often decide, not the language model.** On MAP03 a command residual turned 347
   of Laya's `pickup` answers for a reachable red key into `use_switch`, and looped for ten minutes. It
   changes the command in 21–50 % of decisions. Changes to text only reach the decisions the residual
   leaves alone.
3. **Wording is a weapon.** Small changes to option text moved choices by tens of percent: "Ammo: N" vs
   "Shots left: N"; melee options listing ammo; listing melee first. The heads were trained on one
   wording; changing it is a distribution shift, so test it offline before playing.
4. **Route knowledge transfers, combat survival is the wall.** With generic rules the bot finds MAP04's
   route without anything map-specific in the code. At skill 3, a MAP04 game needs about zero deaths:
   the route takes 500–700 s, and each death restarts it.
5. **Development gains did not transfer to held-out maps.** Our stack and clean doomLaya v0.3.1 were
   level on six held-out maps (0/18 each). Keep a held-out set from the start and play it only with a
   frozen stack.
6. **Offline first, then decide before the batch.** The fastest progress came from replays and rollouts
   with a stated rule for what continues and what stops an experiment.

## Where it stopped

On 2026-10-25 MAP04 at skill 3 had no completion in 76 runs. The park rule in `docs/LAB_NOTEBOOK.md` (no skill-3
MAP04 completion by 2026-10-28) applies. The last lever tested, command-level rollouts (next section), found no command that beats Laya's beyond the noise, so the project is parked here.

### Command rollouts: no command beats Laya's beyond the noise

From 209 fight states up to 25 s before a death (MAP02–04, 7 runs, frozen exp16, GPU servers), the first
command was forced to each offered option and the unchanged stack then played 15 s
(`doom/scenarios.py --commands`, `agent.py --force-first-command`; 1,395 rollouts in about an hour,
`results/doom/command-rollouts-v1.jsonl`). These runs fail the authority audit by design; they were
meant as labels for the command head, never as results. Loss is health lost plus 100 per death.

| First command | States | Deaths | Mean loss | Survives where Laya's dies / reverse | Sign test p |
|---|---|---|---|---|---|
| Laya's own choice | 209 | 71 | 56.9 | – | – |
| wait | 209 | 57 | 49.1 | 34 / 20 | 0.08 |
| explore | 209 | 66 | 53.2 | 32 / 27 | 0.60 |
| attack | 157 | 53 | 56.2 | 21 / 16 | 0.51 |
| pickup | 144 | 49 | 56.0 | 23 / 18 | 0.53 |
| use_switch | 101 | 29 | 52.7 | 12 / 12 | 1.00 |
| retreat | 157 | 62 | 62.6 | 22 / 26 | 0.67 |
| look_back | 209 | 79 | 61.4 | 24 / 32 | 0.35 |

- **The outcome is mostly noise at this horizon.** Replaying Laya's own command as a forced command
  changed whether the player died in 43 of 207 states (21 %). "Another command survived" in 54 of
  Laya's 71 deaths, but with seven noisy alternatives that is what chance gives; best-of-seven loss
  (15.4) is not reachable.
- **No alternative is clearly better.** Only `wait` comes close (14 fewer deaths, p = 0.08), and in
  the same direction on every map (MAP02 24 → 20, MAP03 22 → 17, MAP04 25 → 20). Retreating and looking
  back are worse, as the executor's `retreat` walks back without firing.
- **So there is little to learn here.** Labels from single rollouts would teach the command head
  mostly noise, and even a real 20 % cut in these windows did not carry into games for movement
  (scenarios 18 → 13 deaths, games unchanged). With the deterministic movement rollouts the signal was
  clear; at the command level, 15 s later, it is not.

The approach — a typed System 1 choosing among code-listed commands, with a scripted executor — is at
its limit at skill 3 on MAP04. Doing better needs a better executor in fights (fall back while firing,
use cover) or a policy trained on far more game experience, not another question or wording.

### Open competitors zero-shot

OpenDecider-nano (400M encoder) and OpenDecider-small (4B decoder), both Apache-2.0, answered the same
Doom questions with no Doom training (`doom/opendecider_check.py`). On 1,362 outcome-labelled fight
states their movement regret was 2.74 and 2.63, against 2.24 for doomLaya's Doom-trained Laya head, 1.92
for our outcome-trained head and 3.49 for random. On 300 logged weapon questions they chose a weapon
that cannot hit 95 and 78 times, against Laya's 6. A better general System 1 is not a substitute for
Doom training, so swapping models is not a way past the limit either.

## Open directions

- **Train the command head on game outcomes** (expert iteration) only with repeated rollouts per
  command (single rollouts are 21 % noise in the death outcome); `wait` is the one candidate.
- **A fall-back-while-firing executor action**, so that an avoid decision can be carried out safely.
- **Enemy facts in the option text** (hit chance by distance, melee-only monsters, hitscan shooters),
  tested offline first.
- **An outcome-prediction head** ("will this fight be won?"), trained on the same labels, to drive
  engage/avoid.
- **A stricter "only what has been seen" map mode**, since the current route knowledge is like a full
  automap that also says what every line does.

## Reproducing

- Stack: `ext/doomLaya-dev` (doomLaya v0.3.1 plus `doom/patches/doomLaya-dev.patch`); frozen copies with
  `doom/snapshot_stack.sh`.
- Games: `doom/repeat_map.py` (results in `results/doom/repeat_<map>_<suffix>.json`); scenarios:
  `doom/scenarios.py`; movement rollouts and training: `doom/fight_rollouts.py`,
  `training/finetune_combat_movement.py`.
- Held-out maps: `doom/map_split.json`; played only from `ext/snap/` with `--evaluation`.
