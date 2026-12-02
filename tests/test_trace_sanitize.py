"""Tests for removing people's names, logins and emails from an exported trace."""

from arxiv_curator.utils.trace_sanitize import Sanitizer

NAMES = {"Ada Lovelace", "Grace van der Hopper"}
LOGINS = {"alovelace", "ghopper-dev"}


def test_full_names_and_name_parts_are_replaced() -> None:
    """A full name and a first or last name on its own both become [person]."""
    sanitizer = Sanitizer(NAMES, LOGINS)
    text = "Ada Lovelace asked about chunking; later Ada and Hopper answered."
    assert sanitizer.text(text) == "[person] asked about chunking; later [person] and [person] answered."


def test_common_name_particles_are_kept() -> None:
    """Short or common particles such as 'van der' are not treated as names."""
    assert Sanitizer(NAMES, LOGINS).text("the van der Waals force") == "the van der Waals force"


def test_lowercase_words_that_match_a_name_part_are_kept() -> None:
    """Name parts match only capitalised, so ordinary words stay."""
    assert Sanitizer({"Will Smith"}, set()).text("It will work.") == "It will work."


def test_logins_and_emails_are_replaced() -> None:
    """GitHub logins, with or without @, and any email address are replaced."""
    sanitizer = Sanitizer(NAMES, LOGINS)
    text = "@alovelace pushed; ghopper-dev reviewed; mail ada@example.com"
    assert sanitizer.text(text) == "[handle] pushed; [handle] reviewed; mail [email]"


def test_nested_values_and_keys_are_sanitized() -> None:
    """Strings inside dicts and lists are sanitized, keys too, and other values kept."""
    sanitizer = Sanitizer(NAMES, LOGINS)
    trace = {"spans": [{"outputs": {"Ada Lovelace": 3, "rows": [["alovelace", 5]]}, "duration": 12}]}
    clean = sanitizer.value(trace)
    assert clean == {"spans": [{"outputs": {"[person]": 3, "rows": [["[handle]", 5]]}, "duration": 12}]}
    assert sanitizer.replaced == 2
    assert sanitizer.leaks(clean, NAMES, LOGINS) == set()


def test_leaks_reports_what_remains() -> None:
    """The final check finds a full name or login that is still present."""
    assert Sanitizer(NAMES, LOGINS).leaks({"text": "by alovelace"}, NAMES, LOGINS) == {"alovelace"}
