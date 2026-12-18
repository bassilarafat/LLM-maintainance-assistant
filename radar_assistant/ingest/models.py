from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Section:
    """A contiguous piece of source text with its location in the document."""

    text: str
    page: int | None = None
    heading: str | None = None
    atomic: bool = False  # True = never split (table rows, error-code records)


@dataclass
class ErrorCodeRecord:
    code: str
    title: str = ""
    description: str = ""
    severity: str = ""
    subsystem: str = ""
    causes: str = ""
    actions: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    def to_text(self) -> str:
        lines = [f"Error code: {self.code}"]
        for label, value in (
            ("Title", self.title),
            ("Description", self.description),
            ("Severity", self.severity),
            ("Subsystem", self.subsystem),
            ("Possible causes", self.causes),
            ("Corrective actions", self.actions),
        ):
            if value:
                lines.append(f"{label}: {value}")
        for k, v in self.extra.items():
            if v:
                lines.append(f"{k}: {v}")
        return "\n".join(lines)


@dataclass
class LoadedDocument:
    path: str  # relative to data dir, forward slashes
    category: str  # manuals | error_codes | known_issues | general
    equipment: str  # sub-folder name under the category, or "general"
    title: str
    sections: list[Section] = field(default_factory=list)
    error_codes: list[ErrorCodeRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    id: str
    doc_path: str
    text: str
    page: int | None
    heading: str | None
    category: str
    equipment: str
    title: str

    def index_text(self) -> str:
        """Text used for embedding / keyword indexing: content plus a short context header."""
        header = [self.title]
        if self.heading:
            header.append(self.heading)
        return " | ".join(header) + "\n" + self.text
