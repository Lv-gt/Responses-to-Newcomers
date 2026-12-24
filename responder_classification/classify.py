from pathlib import Path

root = Path(__file__).resolve().parent
GENAI_LOGINS = frozenset((root / "genai.txt").read_text("utf8").splitlines())
# The published bot list and the additional accounts identified in this study.
TRAD = frozenset((root / "traditional.txt").read_text("utf8").splitlines())
SUPPLEMENTAL_TRAD = frozenset(
    (root / "supplemental_traditional.txt").read_text("utf8").splitlines()
)


def normalize_login(login: str | None) -> str:
    return (login or "").strip().lower().removesuffix("[bot]")


def has_github_bot_type(actor_type: str | None) -> bool:
    return any(kind.strip().lower() == "bot" for kind in (actor_type or "").split("|"))


def has_bot_login_suffix(login: str | None) -> bool:
    return (login or "").strip().lower().endswith("[bot]")


def _classify_base_login(
    base_login: str, actor_type: str | None, traditional_logins: frozenset[str], bot_suffix: bool = False
) -> str:
    if base_login and base_login in GENAI_LOGINS:
        return "GenAI_Bot"
    if has_github_bot_type(actor_type):
        return "Trad_Bot"
    if base_login and (
        base_login in traditional_logins or base_login in SUPPLEMENTAL_TRAD or bot_suffix
    ):
        return "Trad_Bot"
    if base_login in ("", "ghost"):
        return "Unknown"
    return "Human"


def classify_actor(
    actor_login: str | None, actor_type: str | None, traditional_logins: frozenset[str]
) -> str:
    """Classify one account using its observed types (e.g. 'Bot|User')."""
    return _classify_base_login(
        normalize_login(actor_login), actor_type, traditional_logins, has_bot_login_suffix(actor_login)
    )


def classify(login, actor_type):
    return classify_actor(login, actor_type, TRAD)


def classify_responses(rows):
    """Return a class per unit_id, grouping named accounts across all input rows.

    Pass the response records from all periods and shards together. Any observed
    GitHub Bot type or [bot] suffix applies to all records of the same account.
    Missing logins and ghost are classified separately for each response.
    """
    named = {}
    bot_logins = set()
    classes = {}
    for row in rows:
        raw = row["login"]
        login = normalize_login(raw)
        actor_type = row["actor_type"]
        if login in ("", "ghost"):
            classes[row["unit_id"]] = classify(raw, actor_type)
            continue
        named.setdefault(login, []).append(row["unit_id"])
        if has_github_bot_type(actor_type) or has_bot_login_suffix(raw):
            bot_logins.add(login)

    for login, unit_ids in named.items():
        observed_type = "Bot" if login in bot_logins else None
        label = _classify_base_login(login, observed_type, TRAD)
        for unit_id in unit_ids:
            classes[unit_id] = label
    return classes
