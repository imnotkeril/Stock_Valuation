"""Learning mode (SPEC AC73.1): one switch, three plain sentences for every section, off by default, nothing else changes."""

import re

import pytest

from StockAnalysisSystem.src import learning
from StockAnalysisSystem.src import navigation as nav
from StockAnalysisSystem.tests.app_driver import LABELS, TAB_KEYS, open_company, open_section
from StockAnalysisSystem.tests.test_labels import ADVICE

#: A promise, a forecast or a call to act
PROMISE = re.compile(r"\b(guarante\w*|always|never|certain(ly)?|sure(ly)?|safe investment|will (rise|grow|fall|go up|go down|beat)|you should|must buy|"
                     r"best (share|stock|company)|proven|risk-free|cheap|bargain|outperform\w*|recommend\w*|advice)\b", re.IGNORECASE)


def expected_sections():
    """Every section of the company page that shows something itself, by the tabs of the application."""
    found = []

    def add(label, path):
        children = LABELS.get(TAB_KEYS.get(label), ())
        for child in children:
            add(child, f"{path}/{child}")
        if not children:
            found.append(path)

    for label in [*nav.COMPANY_SECTIONS, "Peers"]:
        add(label, label)
    return found


ALL = [(f"{part}: {name}", text) for part, entries in learning.texts().items() for name, text in entries.items()]


def test_every_page_and_every_section_has_a_text():
    assert list(learning.texts()["pages"]) and set(learning.texts()["pages"]) == set(nav.PAGES)
    assert list(learning.texts()["sections"]) == expected_sections() and len(expected_sections()) == 47


def test_groups_of_tabs_are_those_of_the_page():
    assert set(learning.GROUPS) == {nav.SECTION_KEY, *TAB_KEYS.values()}


@pytest.mark.parametrize("name, text", ALL, ids=[name for name, _ in ALL])
def test_a_text_is_three_plain_sentences_without_promises(name, text):
    assert set(text) == set(learning.PARTS)
    for sentence in text.values():
        assert sentence[0].isupper() and sentence[-1] in ".?" and len(re.findall(r"[.!?](\s|$)", sentence)) == 1
        assert 30 <= len(sentence) <= 170, len(sentence)
        assert not PROMISE.search(sentence) and not ADVICE.search(sentence)
    assert len({*text.values()}) == 3


def shown(at):
    return [m.value for m in at.markdown if "**What it is.**" in m.value]


def rest(at):
    """Everything on the page except the texts of the learning mode."""
    return ([(m.label, m.value) for m in at.metric], [m.value for m in at.markdown if m.value not in shown(at)], [c.value for c in at.caption],
            [s.value for s in at.subheader], [d.value.to_csv() for d in at.dataframe], [t.label for t in at.tabs], [b.label for b in at.button])


def test_off_by_default_and_nothing_else_changes():
    at = open_company("AAPL", "Financials", "Ratios")
    assert at.sidebar.toggle(key=learning.LEARNING_KEY).value is False and shown(at) == []
    before = rest(at)
    at.sidebar.toggle(key=learning.LEARNING_KEY).set_value(True).run()
    text = learning.texts()["sections"]["Financials/Ratios"]
    assert len(shown(at)) == 1 and all(part in shown(at)[0] for part in text.values())
    assert rest(at) == before
    open_section(at, "Valuation", "Models", "DCF")
    assert len(shown(at)) == 1 and learning.texts()["sections"]["Valuation/Models/DCF"]["what"] in shown(at)[0]
    at.sidebar.radio(key=nav.NAV_KEY).set_value(nav.REPORTS).run()
    assert not at.exception and learning.texts()["pages"]["Reports"]["what"] in shown(at)[0]  # the switch stays on on other pages
    at.sidebar.toggle(key=learning.LEARNING_KEY).set_value(False).run()
    assert shown(at) == []


def test_an_unknown_section_shows_nothing(monkeypatch):
    monkeypatch.setattr(learning.st, "session_state", {learning.LEARNING_KEY: True})
    monkeypatch.setattr(learning.st, "markdown", lambda text: pytest.fail("nothing to show"))
    learning.show_section("ca_tabs_main", "Financials")
    learning.show_section("another group", "Passport")
    learning.show_page("Unknown")
