"""Run the linked checkout from a Codex project without changing the project's cwd."""

from pathlib import Path
import os
import shutil
import sys


def main():
    checkout = Path(__file__).resolve().parents[2]
    entry = checkout / "rigorml.py"
    if not entry.is_file():
        raise SystemExit(
            "Link the skill from a complete RigorML checkout. See .codex/INSTALL.md."
        )
    python = (
        checkout / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    if not python.is_file():
        python = Path(sys.executable)
        if sys.version_info < (3, 12) and (compatible := shutil.which("python3.12")):
            python = Path(compatible)
    # Keep the caller's data paths relative to their project. Do not import its modules.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.setdefault("RIGORML_STUDIO", "auto")
    os.execve(str(python), [str(python), str(entry), *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
