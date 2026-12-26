from pathlib import Path
import subprocess

class WorkspaceToolbox:
    def __init__(self, workdir: Path, timeout_sec: int=30, max_output_chars:int=4000):
        self.workdir = Path(workdir).resolve()
        self.timeout_sec = timeout_sec
        self.max_output_chars = max_output_chars

    def _safe_path(self, rel_path: str) -> Path:
        target = (self.workdir / rel_path).resolve()
        if not target.is_relative_to(self.workdir):
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return target

    def _truncate(self, text:str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        return text[: self.max_output_chars] + "\n...[truncated]..."

    def run_bash(self, command:str) -> str:
        try:
            proc = subprocess.run(command, shell=True, cwd=self.workdir, capture_output=True, text=True, timeout=self.timeout_sec)
            out = (f"exit code: {proc.returncode}\n" f"stdout:\n{proc.stdout}\n" f"stderr:{proc.stderr}")
            return self._truncate(out)
        except subprocess.TimeoutExpired:
            return f"error: command timed out after {self.timeout_sec}"

    def read_file(self, path: str) -> str:
        """Read a file inside the task workspace."""
        try:
            target = self._safe_path(path)
            return self._truncate(target.read_text(encoding="utf-8"))
        except Exception as e:
            return f"error: {e}"

    def write_file(self, path: str, content: str) -> str:
        """Write text to a file inside the task workspace."""
        try:
            target = self._safe_path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"ok: wrote {len(content)} chars to {path}"
        except Exception as e:
            return f"error: {e}"