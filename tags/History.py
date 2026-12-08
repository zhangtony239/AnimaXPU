from collections.abc import Iterable
from datetime import date
from pathlib import Path

from prompt_toolkit.history import FileHistory, History


class DailyFileHistory(History):
    """Persist prompt history as daily date-numbered files under a directory."""

    def __init__(self, history_dir: str | Path = Path("tags/.history")) -> None:
        self.history_dir = Path(history_dir)
        super().__init__()

    def _today_file(self) -> Path:
        return self.history_dir / f"{date.today().isoformat()}.txt"

    def load_history_strings(self) -> Iterable[str]:
        if not self.history_dir.is_dir():
            return
        files = sorted(
            (p for p in self.history_dir.iterdir() if p.is_file() and p.suffix == ".txt"),
            key=lambda p: p.name,
            reverse=True,
        )
        for path in files:
            yield from FileHistory(path).load_history_strings()

    def store_string(self, string: str) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        FileHistory(self._today_file()).store_string(string)
