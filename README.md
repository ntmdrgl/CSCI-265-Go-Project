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
