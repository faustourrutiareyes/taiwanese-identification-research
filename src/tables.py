"""Helpers shared by every step that writes a LaTeX and a Markdown table."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path


def stars(p_value: float) -> str:
    return "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""


def format_p_value(p_value: float) -> str:
    return "<0.001" if p_value < 0.001 else f"{p_value:.3f}"


def latex_row(label: str, cells: Iterable[str]) -> str:
    """One table row, with trailing significance stars set as superscripts."""
    cells = [re.sub(r"(\*+)$", r"$^{\1}$", cell) for cell in cells]
    return f"{label} & " + " & ".join(cells) + " \\\\"


def markdown_row(label: str, cells: Iterable[str]) -> str:
    return f"| {label} | " + " | ".join(cells) + " |"


def markdown_header(columns: Sequence[str], corner: str = "") -> list[str]:
    first = f"| {corner} | " if corner else "| | "
    return [first + " | ".join(columns) + " |", "| --- |" + " ---: |" * len(columns)]


def write_lines(path: Path, lines: Iterable[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(
    path: Path,
    *,
    caption: str,
    label: str,
    n_columns: int,
    header: str,
    body: Sequence[str],
    notes: Sequence[str] = (),
    notes_width: float = 0.95,
    small: bool = True,
) -> None:
    """Wrap `body` in a complete booktabs table environment."""
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        *(["\\small"] if small else []),
        f"\\begin{{tabular}}{{l{'c' * n_columns}}}",
        "\\toprule",
        header,
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
    ]
    if notes:
        lines += [
            f"\\begin{{minipage}}{{{notes_width}\\linewidth}}\\footnotesize",
            f"\\vspace{{4pt}}Notes: {notes[0]}",
            *notes[1:],
            "\\end{minipage}",
        ]
    write_lines(path, [*lines, "\\end{table}"])
