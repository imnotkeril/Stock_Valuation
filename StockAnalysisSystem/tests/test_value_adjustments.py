"""Value adjustments what-if (offline, SPEC F49): claims from SEC data, effect per share, control premium, panel."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src.models import value_adjustments as va
from StockAnalysisSystem.src.utils import sec_edgar as sec


def items(*rows):
    return pd.DataFrame(rows, columns=[va.ITEM, va.EFFECT, va.AMOUNT, va.PROBABILITY, va.TAX])


def test_effect_per_share():
    result = va.adjust_value(100.0, 10e6, items(("Pension", va.REDUCES, 200.0, 100.0, True),
                                                ("Case", va.REDUCES, 100.0, 50.0, False),
                                                ("Land", va.ADDS, 40.0, None, False)))
    assert [r["per_share"] for r in result["rows"]] == pytest.approx([-15.0, -5.0, 4.0])
    assert result["value"] == pytest.approx(84.0) and not result["exceeds"]


def test_no_items_leave_the_value_and_large_claims_stop_at_zero():
    assert va.adjust_value(100.0, 1e6, va.starting_items({}))["value"] == 100.0
    result = va.adjust_value(100.0, 1e6, items(("Case", va.REDUCES, 500.0, 100.0, False)))
    assert result["value"] == 0.0 and result["exceeds"]


def test_half_filled_rows():
    result = va.adjust_value(10.0, 1e6, items((None, None, 1.0, None, None), ("Empty", va.REDUCES, None, 50.0, True),
                                              ("Negative", va.REDUCES, -5.0, 50.0, True), ("Over", va.REDUCES, 1.0, 300.0, False)))
    assert [(r["item"], r["per_share"]) for r in result["rows"]] == [("Unnamed item", -1.0), ("Over", -1.0)]


def test_covered_premium():
    assert va.covered_premium(130.0, 100.0) == pytest.approx(0.3)
    assert va.covered_premium(80.0, 100.0) == pytest.approx(-0.2)


def test_starting_probabilities():
    assert set(va.CLAIM_DEFAULTS) == set(sec.CLAIM_CONCEPTS)
    claims = {va.CLEAN_UP: 2e9, "Disputed taxes": 1e9}
    assert va.starting_items(claims, "Energy")[va.PROBABILITY].tolist() == [100.0, 50.0]
    assert va.starting_items(claims, "Utilities")[va.PROBABILITY].tolist() == [0.0, 50.0]
    assert va.starting_items(claims)[va.AMOUNT].tolist() == [2000.0, 1000.0]


def _facts(monkeypatch, concepts):
    def units(values):
        return {"units": {"USD": [{"end": f"{year}-12-31", "val": value, "filed": f"{year + 1}-02-01", "form": "10-K",
                                   "fp": "FY"} for year, value in values.items()]}}

    facts = {"facts": {"us-gaap": {name: units(values) for name, values in concepts.items()}}}
    monkeypatch.setattr(sec, "get_cik", lambda ticker: "0000000001")
    monkeypatch.setattr(sec, "PREDECESSOR_CIKS", {1: 2})
    monkeypatch.setattr(sec, "_cached_json", lambda name, url: facts if name == "facts_0000000002" else {"facts": {}})


def test_claims_use_one_group_of_the_last_balance_sheet(monkeypatch):
    _facts(monkeypatch, {
        "Assets": {2024: 100.0, 2025: 110.0},
        "PensionAndOtherPostretirementDefinedBenefitPlansLiabilitiesNoncurrent": {2025: 8.0},
        "PensionAndOtherPostretirementDefinedBenefitPlansCurrentLiabilities": {2025: 1.0},
        "OtherPostretirementDefinedBenefitPlanLiabilitiesNoncurrent": {2025: 3.0},  # part of the 8.0
        "LitigationReserve": {2024: 5.0},  # an older year is not used
        "UnrecognizedTaxBenefits": {2025: 0.0},
    })
    found = sec.get_claims("X")
    assert found["as_of"] == pd.Timestamp("2025-12-31")
    assert found["claims"] == {"Pension and retiree benefit deficit": 9.0}


def test_a_partly_tagged_group_does_not_hide_the_whole_claim(monkeypatch):
    _facts(monkeypatch, {  # Boeing 2025
        "Assets": {2025: 110.0},
        "PensionAndOtherPostretirementAndPostemploymentBenefitPlansLiabilitiesCurrent": {2025: 0.4},
        "DefinedBenefitPensionPlanLiabilitiesNoncurrent": {2025: 4.0},
        "OtherPostretirementDefinedBenefitPlanLiabilitiesNoncurrent": {2025: 2.0},
    })
    assert sec.get_claims("X")["claims"] == {"Pension and retiree benefit deficit": 6.0}


def test_no_annual_report_gives_nothing(monkeypatch):
    _facts(monkeypatch, {})
    assert sec.get_claims("X") == {}


def _panel():
    from unittest.mock import patch

    import pandas as pd

    from StockAnalysisSystem.src.pages.company_analysis import adjustments_panel as panel

    class Factory:
        def get_company_valuation(self, *args, **kwargs):
            return {"value_per_share": 120.0, "current_price": 100.0}

    claims = {"as_of": pd.Timestamp("2025-12-31"), "claims": {"Disputed taxes": 40e6}}
    with patch.object(panel, "get_valuation_factory", Factory), patch.object(panel.sec_edgar, "is_configured", lambda: True), \
            patch.object(panel.sec_edgar, "get_claims", lambda ticker: claims):
        panel.render_adjustments("X", {}, "Industrials", {"shares": 1e6, "price": 100.0})


def test_panel_fills_in_claims_and_compares_the_premium():
    at = AppTest.from_function(_panel, default_timeout=60).run()
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Adjusted value"] == "$120.00" and values["Highest premium covered"] == "20.0%"
    assert any("$10.00 per share above" in m.value for m in at.markdown)
    at.button(key="val_claims_X").click().run()
    assert not at.exception
    assert any("does not mean zero: pension" in c.value for c in at.caption)
    values = {m.label: m.value for m in at.metric}
    assert values["Fair value"] == "$120.00" and values["Adjusted value"] == "$100.00"
    assert values["Highest premium covered"] == "None"
    assert values["Adjustments per share"] == "-$20.00"
    at.slider(key="val_control_premium").set_value(0).run()
    assert not at.exception
