"""Keep the README decision table aligned with the policy engine."""

import re
from pathlib import Path

import ml_sentinel.policy.engine as engine

README_PATH = Path(__file__).resolve().parents[1] / "README.md"


def policy_rules_in_source_order():
    # Each rule returns `PolicyAction.<ACTION>, "<reason>"`; source order is
    # evaluation order because the engine returns the first match.
    source = Path(engine.__file__).read_text()
    return re.findall(r'PolicyAction\.([A-Z_]+),\s*"([a-z_]+)"', source)


def readme_policy_table():
    readme = README_PATH.read_text()
    section = readme.split("## Reliability Policy", maxsplit=1)[1]
    section = section.split("\n## ", maxsplit=1)[0]
    rows = re.findall(
        r"^\| (\d+) \| [^|]+ \| `([A-Z_]+)` \| `([a-z_]+)` \|$",
        section,
        flags=re.MULTILINE,
    )
    return [(int(priority), action, reason) for priority, action, reason in rows]


def test_readme_policy_table_matches_engine_rules():
    table = readme_policy_table()
    rules = policy_rules_in_source_order()

    assert [priority for priority, _, _ in table] == list(
        range(1, len(table) + 1)
    )
    assert [(action, reason) for _, action, reason in table] == rules


def test_policy_rules_use_known_actions():
    actions = {member.name for member in engine.PolicyAction}

    assert {action for action, _ in policy_rules_in_source_order()} <= actions
