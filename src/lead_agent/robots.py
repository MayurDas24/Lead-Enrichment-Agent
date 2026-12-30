"""Minimal robots.txt matcher following RFC 9309, including * and $ wildcards.

urllib.robotparser treats wildcards literally, so rules like 'Disallow: /*?ctx='
would be ignored.
"""

import re
from urllib.parse import urlsplit


class RobotsRules:
    def __init__(self, text: str = "", agent: str = "leadenrichmentagent") -> None:
        groups: dict[str, list[tuple[bool, str]]] = {}
        agents: list[str] = []
        in_rules = False
        for raw in text.splitlines():
            field, _, value = raw.split("#", 1)[0].partition(":")
            field, value = field.strip().lower(), value.strip()
            if field == "user-agent":
                if in_rules:
                    agents, in_rules = [], False
                agents.append(value.lower())
                groups.setdefault(value.lower(), [])
            elif field in {"allow", "disallow"}:
                in_rules = True
                if value:
                    for name in agents:
                        groups[name].append((field == "allow", value))
        self._rules = groups.get(agent, groups.get("*", []))

    def allows(self, url: str) -> bool:
        parts = urlsplit(url)
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        matches = [(len(p), allow) for allow, p in self._rules if _matches(p, target)]
        # Longest rule wins; on a tie, Allow (True) wins.
        return max(matches)[1] if matches else True


def _matches(pattern: str, target: str) -> bool:
    anchored = pattern.endswith("$")
    body = ".*".join(re.escape(part) for part in pattern.removesuffix("$").split("*"))
    return re.match(body + ("$" if anchored else ""), target) is not None
