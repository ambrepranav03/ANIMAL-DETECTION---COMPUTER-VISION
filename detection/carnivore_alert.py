"""Carnivore alert construction and cooldown logic."""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime


def pluralize(name: str, n: int) -> str:
    if n == 1:
        return name
    low = name.lower()
    if low.endswith("wolf"):
        return name[:-1] + "ves"
    if low.endswith(("s", "x", "sh", "ch")):
        return name + "es"
    return name + "s"


@dataclass
class AlertInfo:
    total: int
    species_counts: dict
    mode: str
    timestamp: str

    @property
    def title(self) -> str:
        return "CARNIVORE DETECTED!"

    @property
    def subtitle(self) -> str:
        return f"{self.total} Carnivorous {'Animal' if self.total == 1 else 'Animals'} Identified"

    def species_lines(self) -> list[str]:
        return [f"{n} {pluralize(s, n)}" for s, n in sorted(self.species_counts.items(), key=lambda kv: -kv[1])]


def build_alert(carnivore_names: list[str] | Counter, mode: str) -> AlertInfo | None:
    counts = Counter(carnivore_names)
    total = sum(counts.values())
    if total == 0:
        return None
    return AlertInfo(total, dict(counts), mode, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def alert_html(alert: AlertInfo | None) -> str:
    if alert is None:
        return '<div class="cv-safe">NO CARNIVORES DETECTED</div>'
    items = "".join(f"<li>{line}</li>" for line in alert.species_lines())
    return (f'<div class="cv-alert"><div class="cv-alert-title">&#9888; {alert.title}</div>'
            f'<div class="cv-alert-sub">{alert.subtitle}</div>'
            f'<div class="cv-alert-label">Detected species:</div><ul>{items}</ul>'
            f'<div class="cv-alert-meta">Mode: {alert.mode} &nbsp;|&nbsp; {alert.timestamp}</div></div>')


class AlertManager:
    """Event-based alerts: fire when a NEW carnivore appears, at most once per cooldown."""

    def __init__(self, cooldown: float = 8.0):
        self.cooldown = float(cooldown)
        self._last = -1e9
        self._pending = False
        self.fired = 0

    def check(self, current_carnivores: list[str], new_carnivores: int, mode: str,
              now: float | None = None) -> AlertInfo | None:
        now = time.monotonic() if now is None else now
        if new_carnivores > 0:
            self._pending = True
        if self._pending and current_carnivores and now - self._last >= self.cooldown:
            self._pending, self._last = False, now
            self.fired += 1
            return build_alert(current_carnivores, mode)
        if not current_carnivores:
            self._pending = False   # animal left before cooldown expired
        return None
