"""Compatibility entry point for existing SuperML commands and imports."""

from rigorml import COMMANDS, RESEARCH, ROOT, brief, doctor, link_skills, main

__all__ = ["COMMANDS", "RESEARCH", "ROOT", "brief", "doctor", "link_skills", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
