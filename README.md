# CSCI-265-Go-Project


*This repository is built and tested with python 3.12*

### 1. Clone and enter the project

```bash
git https://github.com/ntmdrgl/CSCI-265-Go-Project
cd CSCI-265-Go-Project
```

### 2. Create and activate a virtual environment

**Windows (PS):**
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

> If PowerShell refuses to run the activation script, run
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, then retry. *
> 
> \* https://stackoverflow.com/a/4038991

**Windows (CMD):**
```bat
py -3.12 -m venv .venv
.venv\Scripts\Activate.bat
```

**Linux/MacOS:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install requirements

*Must be done in this order, as some packages may depend on torch.*

```bash
pip install -r requirements-torch.txt
pip install -r requirements.txt
```

### Batched self-play training

```powershell
python train.py --games 1000 --self-play-games 8 --updates-per-iteration 4 --batch-size 128
```

These are the defaults: play eight concurrent games with frozen weights and
batched neural-network inference, add the completed games to replay, then
perform four training updates, each on a fresh batch of 128 sampled trajectory
segments. The logged and checkpointed loss is the mean across these updates. Each game
has its own MCTS tree and random stream, and receives `--simulations` searches
per move. Finished games leave the inference batch while the others continue.
Warm-up also uses batched self-play, without training updates.

`--games` counts individual training games, excluding warm-up. The final group
may contain fewer than eight games and still triggers the configured updates.
For example, 1,000 games produce 125 iterations and 500 optimizer updates.
Use `--updates-per-iteration` to change the update count; there is no
`--updates-per-game` option.
Logs report each group's game range, move counts, outcomes, loss, elapsed time,
cumulative time, and ETA. Checkpoints save at the group boundary after crossing
`--checkpoint-every` games and at completion, using the actual game count in
the filename. Resume restores the game/update counts and compact replay.

### Visualize MuZero self-play

```powershell
python -m mcts.mcts_selfplay --moves 3 --simulations 800 --iterations 4
```

This finds the unique `game_002800.pt` under `checkpoints/` and writes
`mcts/mcts_selfplay.svg`. You can also pass a checkpoint explicitly:

```powershell
python mcts/mcts_selfplay.py checkpoints/YOUR_RUN/game_002800.pt --moves 3 --output mcts/mcts_selfplay.svg
```

The SVG uses the layout of `mcts/mcts_visualize.py`: each row shows initialization,
the first requested search iterations, and the move actually played using all
simulations. It displays network priors before/after root noise, leaf values,
selected paths, PUCT scores, visits, and final move probabilities. Both colors
use the frozen checkpoint with training self-play noise and temperature.
Each move also includes three policy histograms with probability on the vertical
axis: the legal-masked prediction network policy, that policy after root noise,
and the MCTS visit distribution after all simulations (before temperature). Charts share the same
action order and axis limits, include pass, and highlight the played move in
orange. Hover over bars for exact probabilities. All three use a log probability
scale automatically when positive probabilities span more than 100 times;
zero-probability and illegal actions have no bar.
Below each tree, one PUCT histogram shows the root's legal candidate moves
sorted by score, with only the selected move labeled and highlighted in orange.
Scores are captured before that iteration's
backup, and hovering a bar shows the move and exact score. The initialization
tree shows the first selection's scores and chosen move as well.
`--moves` limits the actual moves played; it defaults to one.
Use `--start-move 20 --moves 3` to play the first 19 moves without rendering,
then visualize moves 20 through 22. Move numbers start at 1. Earlier moves use
the same checkpoint, simulation budget, and random stream, preserving the
self-play trajectory for a given seed. If the game ends before the requested
move, the script reports an error without replacing the SVG.
Use `--device cpu`, `--seed`, or `--komi` to override the device, random seed,
or checkpoint training komi. The checkpoint is not updated.

MuZero searches hidden states with learned dynamics, masking legality only at
the root. Search boards show the legal prefix of the selected action sequence,
and flag continuations that OpenSpiel cannot replay. Node values belong to the
player to move at that node; backup alternates signs. These are neural value
predictions rather than the random rollouts used by `mcts/mcts_visualize.py`.
Run that visualizer with `python -m mcts.mcts_visualize`; its default output
is `mcts/mcts_visualize.svg`. Both scripts save beside their source files
unless `--output` is supplied.

### Checkpoint evaluation with GNU Go

Training and evaluation default to **9x9 with 7.0 komi**. Override this with
`--komi 7.5` when reproducing an older experiment. Loading compact replay
recomputes final outcomes using the selected komi; saved checkpoint files are
not modified.

Download [GNU Go 3.8 for Windows](https://gnugo.baduk.org/) and extract the
archive into `gnugo-3.8/` in this repository, keeping any included DLLs with
`gnugo.exe`. Evaluation automatically finds this local installation.
GNU Go runs on the CPU and needs no model download or GPU setup. Use the
following command from the project folder:

```powershell
python evaluate.py checkpoints/muzero_YOUR_RUN/game_001000.pt --games-per-pair 10 --simulations 256
```

Pass the **last checkpoint file to evaluate**. The evaluator selects five
evenly spaced entries in game-number order from that run, including the first
checkpoint and the specified last checkpoint. Later checkpoints are excluded;
if fewer than five exist, all available checkpoints through that file are used.
Spacing is by checkpoint index. The selected files are printed and saved in
`config.json`. These checkpoints, random, and GNU Go form one round-robin
tournament. Every pair plays shared openings
with colors swapped. Random is fixed at **0 Elo**; GNU Go and the checkpoints
receive estimated ratings relative to random. GNU Go's fixed playing level is
a repeatable opponent, not a fixed numerical Elo.

GNU Go defaults to **level 10** for every match. Set `--gnugo-level 1` through
`10` to choose a different fixed level; use the same level and engine version
when comparing evaluations. `--simulations` controls only MuZero's search.
If the local installation is absent, the evaluator looks for `gnugo` on PATH.
Use `--gnugo-executable PATH` to select another installation.

Results go into `evaluations/<run-name>/tournament_<date>/`: `matches.jsonl`,
`ratings.csv`, checkpoint metadata, configuration, openings, and the PNG/SVG
graph of Elo versus training steps. `gnugo.json` records the engine version,
executable hash, rules, and level; `gnugo.log` captures engine diagnostics.
The graph shows both random and GNU Go as reference lines.

Every Elo figure also has an `elo_vs_training_steps.json` file beside it.
It preserves numeric ratings, confidence limits, training steps, checkpoint
metadata, baseline information, axis definitions, and whether the data is mock.
Keep this file to redraw the figure with different visuals without rerunning
matches or loading model weights. The existing `matches.jsonl`, `ratings.csv`,
and tournament configuration remain available for deeper analysis or refitting Elo.
For example, after editing `plot_elo` to change its styling:

```python
import json
from pathlib import Path
from evaluate import plot_elo

folder = Path("evaluations/YOUR_RUN/YOUR_TOURNAMENT")
data = json.loads((folder / "elo_vs_training_steps.json").read_text())
destination = folder / "restyled"
destination.mkdir(exist_ok=True)
plot_elo(data["ratings"], destination, mock=data["mock"])
```

OpenSpiel remains the referee and scores completed games. GNU Go uses area
scoring and simple ko, with the same board size and komi. OpenSpiel's
repetition-draw and move-limit handling still apply. Changing evaluation komi
does not retrain checkpoints created with a different komi.
