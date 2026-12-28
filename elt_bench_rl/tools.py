from pathlib import Path
import subprocess
import uuid


class WorkspaceToolbox:
    """Safe file and shell tools scoped to a single task workspace."""

    def __init__(
        self,
        workdir: Path,
        timeout_sec: int = 30,
        max_output_chars: int = 4000,
    ):
        self.workdir = Path(workdir).resolve()
        self.timeout_sec = timeout_sec
        self.max_output_chars = max_output_chars

    def _safe_path(self, rel_path: str) -> Path:
        target = (self.workdir / rel_path).resolve()
        if not target.is_relative_to(self.workdir):
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return target

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        return text[: self.max_output_chars] + "\n...[truncated]..."

    def run_bash(self, command: str) -> str:
        """Execute a bash command inside the task workspace."""
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self.workdir,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
            )
            out = (
                f"exit_code: {proc.returncode}\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}"
            )
            return self._truncate(out)
        except subprocess.TimeoutExpired:
            return f"error: command timed out after {self.timeout_sec}s"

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

    def close(self) -> None:
        """Release any resources held by this toolbox."""
        return None


class DockerWorkspaceToolbox(WorkspaceToolbox):
    """Runs bash commands inside a Docker container mounted to the task workspace."""

    def __init__(
        self,
        workdir: Path,
        image: str = "elt-swe",
        networks: tuple[str, ...] = ("elt-docker_elt_network", "kind"),
        container_workdir: str = "/workspace",
        timeout_sec: int = 120,
        max_output_chars: int = 6000,
    ):
        super().__init__(
            workdir=workdir,
            timeout_sec=timeout_sec,
            max_output_chars=max_output_chars,
        )
        self.image = image
        self.networks = networks
        self.container_workdir = container_workdir
        self.container_name = f"elt-rl-{uuid.uuid4().hex[:10]}"
        self._start_container()

    def _start_container(self) -> None:
        primary_net = self.networks[0] if self.networks else None
        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            self.container_name,
            "-v",
            f"{self.workdir}:{self.container_workdir}",
            "-w",
            self.container_workdir,
        ]
        if primary_net:
            cmd.extend(["--network", primary_net])
        cmd.extend([self.image, "sleep", "infinity"])

        subprocess.run(cmd, check=True, capture_output=True, text=True)

        # Attach any extra networks (e.g. 'kind' so Airbyte is reachable too)
        for extra_net in self.networks[1:]:
            subprocess.run(
                ["docker", "network", "connect", extra_net, self.container_name],
                check=False,
                capture_output=True,
                text=True,
            )

    def run_bash(self, command: str) -> str:
        """Execute a bash command inside the episode's Docker container."""
        try:
            proc = subprocess.run(
                [
                    "docker",
                    "exec",
                    "-w",
                    self.container_workdir,
                    self.container_name,
                    "bash",
                    "-lc",
                    command,
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
            )
            out = (
                f"exit_code: {proc.returncode}\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}"
            )
            return self._truncate(out)
        except subprocess.TimeoutExpired:
            return f"error: command timed out after {self.timeout_sec}s"

    def close(self) -> None:
        subprocess.run(
            ["docker", "rm", "-f", self.container_name],
            check=False,
            capture_output=True,
            text=True,
        )
