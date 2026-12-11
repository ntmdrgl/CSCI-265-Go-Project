"""Small GTP adapter for a locally installed GNU Go executable."""

import hashlib
from pathlib import Path
import queue
import shutil
import subprocess
import threading


GNUGO_MOVE_COMMAND = "kgs-genmove_cleanup"


class GNUGoPlayer:
    def __init__(self, executable, level, log_path, timeout=120):
        executable = shutil.which(str(executable))
        if executable is None:
            raise FileNotFoundError("GNU Go not found. Set --gnugo-executable to the path to gnugo.exe.")
        self.timeout = timeout
        self.lines = queue.Queue()
        self.log = Path(log_path).open("w", encoding="utf-8")
        command = [executable, "--mode", "gtp", "--level", str(level),
                   "--chinese-rules", "--simple-ko", "--seed", "1"]
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                text=True, bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self.reader = threading.Thread(target=self._read_output, daemon=True)
            self.reader.start()
            version = self.command("version")
            with Path(executable).open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            self.metadata = {
                "version": version,
                "executable": str(Path(executable).resolve()),
                "executable_sha256": digest,
                "command": command,
                "move_command": GNUGO_MOVE_COMMAND,
                "level": level,
                "rules": {"scoring": "AREA", "ko": "SIMPLE", "suicide": False},
                "seed": "Reset to match seed before each game",
            }
        except Exception:
            self.close()
            raise

    def _read_output(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def command(self, text):
        self.process.stdin.write(text + "\n")
        self.process.stdin.flush()
        response = []
        while True:
            try:
                line = self.lines.get(timeout=self.timeout)
            except queue.Empty as error:
                raise TimeoutError(f"GNU Go timed out: {text}") from error
            if line is None:
                raise RuntimeError(f"GNU Go exited while processing: {text}; see gnugo.log")
            line = line.strip()
            if not line:
                if response:
                    break
                continue
            response.append(line)
        reply = "\n".join(response)
        if not reply.startswith("="):
            raise RuntimeError(f"GNU Go rejected {text!r}: {reply}")
        return reply[1:].strip()

    def reset(self, game, seed):
        parameters = game.get_parameters()
        self.command(f"boardsize {parameters['board_size']}")
        self.command("clear_board")
        self.command(f"komi {parameters['komi']}")
        self.command(f"set_random_seed {seed}")

    def choose_action(self, state):
        """Play through dead-stone cleanup before passing; also updates GNU Go."""
        color = "B" if state.current_player() == 0 else "W"
        vertex = self.command(f"{GNUGO_MOVE_COMMAND} {color}").upper()
        if vertex == "RESIGN":
            return "resign"
        legal = {
            state.action_to_string(state.current_player(), action).split()[-1].upper(): action
            for action in state.legal_actions()
        }
        if vertex not in legal:
            raise RuntimeError(f"GNU Go selected {vertex}, which OpenSpiel considers illegal")
        return legal[vertex]

    def play(self, state, action):
        """Apply an opening or opponent move to GNU Go."""
        move = state.action_to_string(state.current_player(), action)
        self.command("play " + move)

    def close(self):
        if hasattr(self, "process"):
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if hasattr(self, "reader"):
                self.reader.join(timeout=1)
            self.process.stdin.close()
            self.process.stdout.close()
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
