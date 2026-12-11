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

### Model training

```powershell
python train.py --games 5000 --blocks 8 --channels 256
```

### Model evaluation

Evaluation rates checkpoints against random at **0 Elo** and GNU Go 3.8 at
an of **431 Elo**. 

Download [GNU GO 3.8](https://www.gnu.org/software/gnugo/download.html) and place gnugo-3.8 folder inside of the repository.

Evaluate checkpoints directly:

```powershell
python evaluate.py checkpoints/RUN_DIR --checkpoint-interval 500 --games-per-pair 10
```
