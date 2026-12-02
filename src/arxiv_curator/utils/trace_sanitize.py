"""Remove people's names, emails and handles from an exported trace before it is shared.

A trace holds course text: transcript turns, chat-derived Genie rows and slides, some of which name students
(proposal/TRACING.md). The names to remove come from the course's own tables: every chat sender, transcript
speaker and GitHub actor. Full names, and each capitalised part of a name of three letters or more, become
`[person]`; GitHub logins become `[handle]`; any email address becomes `[email]`. It over-redacts rather than
under-redacts: a word that is also a name part is removed wherever it appears capitalised.
"""

import re
from typing import Any

from databricks.sdk import WorkspaceClient

from arxiv_curator.config import ProjectConfig

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
PERSON, HANDLE, EMAIL_MARK = "[person]", "[handle]", "[email]"
# Name parts too common to be told apart from ordinary words.
NAME_STOPWORDS = {"van", "der", "den", "von", "the", "and", "del", "bin"}


def people(w: WorkspaceClient, cfg: ProjectConfig) -> tuple[set[str], set[str]]:
    """Read the names and GitHub logins the course data holds.

    Args:
        w: An authenticated workspace client.
        cfg: The project configuration for the target environment.

    Returns:
        The display names of chat senders and transcript speakers, and the GitHub logins of event actors.

    """
    schema = cfg.full_schema_name

    def column(statement: str) -> set[str]:
        """Run a one-column query on the warehouse.

        Args:
            statement: The SQL.

        Returns:
            The column's non-empty values.

        """
        result = w.statement_execution.execute_statement(
            statement=statement, warehouse_id=cfg.warehouse_id, wait_timeout="50s"
        )
        return {row[0] for row in (result.result.data_array or []) if row[0]}

    names = column(
        f"SELECT DISTINCT sender FROM {schema}.lecture_chat "
        f"UNION SELECT DISTINCT speaker FROM {schema}.lecture_transcript"
    )
    logins = column(f"SELECT DISTINCT actor FROM {schema}.github_events")
    return names, logins


def name_pattern(names: set[str]) -> re.Pattern[str] | None:
    """Build one pattern matching every full name and every capitalised name part.

    Args:
        names: Display names, such as chat senders.

    Returns:
        The pattern, longest alternatives first, or None when there are no names.

    """
    terms = set()
    for name in names:
        name = name.strip()
        if not name:
            continue
        terms.add(name)
        for part in re.split(r"[\s,()]+", name):
            if len(part) >= 3 and part[0].isupper() and part.lower() not in NAME_STOPWORDS:
                terms.add(part)
    if not terms:
        return None
    alternatives = "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
    return re.compile(rf"(?<![\w@])({alternatives})(?!\w)")


def login_pattern(logins: set[str]) -> re.Pattern[str] | None:
    """Build one case-insensitive pattern matching every GitHub login, with or without a leading `@`.

    Args:
        logins: GitHub logins.

    Returns:
        The pattern, or None when there are no logins.

    """
    terms = sorted({login.strip() for login in logins if login.strip()}, key=len, reverse=True)
    if not terms:
        return None
    return re.compile(rf"@?(?<![\w-])({'|'.join(re.escape(t) for t in terms)})(?![\w-])", re.IGNORECASE)


class Sanitizer:
    """Replaces names, logins and emails in any JSON-like value."""

    def __init__(self, names: set[str], logins: set[str]) -> None:
        """Compile the patterns.

        Args:
            names: Display names to remove.
            logins: GitHub logins to remove.

        """
        self._names = name_pattern(names)
        self._logins = login_pattern(logins)
        self.replaced = 0

    def text(self, value: str) -> str:
        """Sanitize one string, counting the replacements.

        Args:
            value: The string.

        Returns:
            The string with emails, logins and names replaced, in that order.

        """
        for pattern, mark in ((EMAIL, EMAIL_MARK), (self._logins, HANDLE), (self._names, PERSON)):
            if pattern is not None:
                value, count = pattern.subn(mark, value)
                self.replaced += count
        return value

    def value(self, value: Any) -> Any:  # noqa: ANN401 - any JSON value
        """Sanitize a JSON-like value: every string inside dicts and lists, keys included.

        Args:
            value: The value.

        Returns:
            A sanitized copy.

        """
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.value(key): self.value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.value(item) for item in value]
        return value

    def leaks(self, value: Any, names: set[str], logins: set[str]) -> set[str]:  # noqa: ANN401
        """Find any full name or login still present in a value, as a final check.

        Args:
            value: The sanitized value.
            names: The display names.
            logins: The GitHub logins.

        Returns:
            Each full name or login found; empty when the value is clean.

        """
        text = str(value)
        found = {name for name in names if name and name in text}
        return found | {
            login
            for login in logins
            if login and re.search(rf"(?<![\w-]){re.escape(login)}(?![\w-])", text, re.IGNORECASE)
        }
