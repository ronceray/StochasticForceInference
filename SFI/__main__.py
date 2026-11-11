"""Command line entry point: ``python -m SFI``.

``python -m SFI``               version and pointers
``python -m SFI guide``         the guide for AI agents (Markdown, matched to this version)
``python -m SFI guide --skill`` the same guide as an Agent Skill file (``SKILL.md``)
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources

DOCS_URL = "https://stochasticforceinference.readthedocs.io"
GUIDE_FILE = "AGENT_GUIDE.md"

#: Agent Skill metadata (lowercase-hyphen name; description at most 1024 characters).
SKILL_NAME = "stochastic-force-inference"
SKILL_DESCRIPTION = (
    "Infer stochastic differential equations (Langevin dynamics) from time series and trajectory data "
    "with the SFI Python package (StochasticForceInference): drift or force and diffusion fields, "
    "Kramers-Moyal / Fokker-Planck coefficients, sparse equation discovery, interaction forces, "
    "entropy production, overdamped or underdamped dynamics. Use when the user has a continuous time series "
    "(tracked positions or trajectories, population abundances, gene-expression or concentration levels, "
    "other measured signals) and wants the equation of motion, the noise level, the interactions between "
    "variables, or a simulator of the fitted model."
)


def guide_text() -> str:
    """Return the guide for AI agents shipped with this version of SFI."""
    return resources.files("SFI").joinpath(GUIDE_FILE).read_text(encoding="utf-8")


def skill_text() -> str:
    """Return the guide with Agent Skill front matter, ready to save as ``SKILL.md``."""
    # A JSON string is a valid double-quoted YAML scalar: the description's colons stay literal.
    return f"---\nname: {SKILL_NAME}\ndescription: {json.dumps(SKILL_DESCRIPTION)}\n---\n\n" + guide_text()


def main(argv: list[str] | None = None) -> int:
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="python -m SFI",
        description="Stochastic Force Inference: learn Langevin equations from time series.",
    )
    parser.add_argument("--version", action="version", version=f"SFI {__version__}")
    commands = parser.add_subparsers(dest="command")
    guide = commands.add_parser("guide", help="print the guide for AI agents (Markdown)")
    guide.add_argument(
        "--skill",
        action="store_true",
        help="print it as an Agent Skill file: python -m SFI guide --skill > <skills dir>/" + SKILL_NAME + "/SKILL.md",
    )
    args = parser.parse_args(argv)

    if args.command == "guide":
        sys.stdout.write(skill_text() if args.skill else guide_text())
        return 0

    print(f"SFI (StochasticForceInference) {__version__}")
    print(f"Documentation:        {DOCS_URL}")
    print("Guide for AI agents:  python -m SFI guide")
    return 0


if __name__ == "__main__":
    sys.exit(main())
