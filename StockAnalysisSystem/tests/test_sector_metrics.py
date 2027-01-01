"""Sector metrics and figures typed in by hand (SPEC F67, AC67.1)."""

from datetime import date

import pandas as pd
import pytest

from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.models.capital_allocation import AnnualFacts
from StockAnalysisSystem.src.scoring import metrics as rating
from StockAnalysisSystem.src.universe import build, sources
from StockAnalysisSystem.src.universe.store import UniverseStore
from StockAnalysisSystem.src.utils import sector_inputs as si


def one(scheme, **figures):
    """Metrics of a single row; ``item=value`` is the newest year, ``item_1=value`` the year before."""
    plain = {"market_cap"}
    row = {k if k in plain or k[-2:] in ("_1", "_2", "_3") else f"{k}_0": v for k, v in figures.items()}
    return sm.compute(pd.DataFrame([row]), scheme).iloc[0]


def annual(years):
    """Company facts with one annual report per calendar year: {year: {concept: value}}."""
    points = {c for item in sm.ITEMS.values() if item.point for c in item.concepts}
    points |= {c for names in sources.INSTANT_CONCEPTS.values() for c in names}
    tags = {}
    for year, figures in years.items():
        for concept, value in figures.items():
            fact = {"end": f"{year}-12-31", "val": value, "form": "10-K", "fp": "FY", "fy": year, "filed": f"{year + 1}-02-15", "accn": f"a{year}"}
            if concept not in points:
                fact["start"] = f"{year}-01-01"
            unit = "shares" if "Shares" in concept else "USD"
            tags.setdefault(concept, {"units": {unit: []}})["units"][unit].append(fact)
    return AnnualFacts([{"cik": 1, "facts": {"us-gaap": tags}}])


@pytest.fixture
def sectors(tmp_path, monkeypatch):
    found = UniverseStore(tmp_path / "sectors.db")
    monkeypatch.setattr(sm, "store", lambda: found)
    return found


@pytest.fixture
def user_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(si.user_store, "USER_DIR", tmp_path, raising=False)
    kept = {}
    monkeypatch.setattr(si.user_store, "load", lambda name: kept.get(name, {}))
    monkeypatch.setattr(si.user_store, "save", lambda name, data: kept.__setitem__(name, data))
    return kept


# ---------------------------------------------------------------------------
# Sets of metrics
# ---------------------------------------------------------------------------
def test_every_sector_has_its_metrics_with_formula_and_reason():
    assert set(sm.METRICS) == set(sm.SCHEMES) == set(si.FIELDS)
    for scheme, metrics in sm.METRICS.items():
        assert 6 <= len(metrics) <= 8, scheme
        assert len({m.key for m in metrics}) == len(metrics), scheme
        for metric in metrics:
            assert metric.formula and metric.why.endswith((".", "!")), (scheme, metric.key)
            assert sm.reason_missing(metric).endswith("."), metric.key
    assert set(sm.EXTRA) <= set(sm.SCHEMES)
    assert {item for items in sm.EXTRA.values() for item in items} == set(sm.ITEMS)


@pytest.mark.parametrize("sector, industry, scheme", [
    ("Technology", "Software - Infrastructure", "Technology"), ("Financial Services", "Banks - Diversified", sm.BANKS),
    ("Financials", "Banks—Regional", sm.BANKS), ("Financial Services", "Insurance - Life", sm.INSURERS),
    ("Financial Services", "Credit Services", sm.OTHER_FINANCIALS), ("Consumer Cyclical", "Home Improvement Retail", "Consumer Discretionary"),
    ("Basic Materials", "Copper", "Materials"), (None, None, None)])
def test_scheme_of_a_company(sector, industry, scheme):
    assert sm.scheme_of(sector, industry) == scheme


# ---------------------------------------------------------------------------
# Formulas by hand
# ---------------------------------------------------------------------------
def test_technology():
    found = one("Technology", revenue=120, revenue_1=100, revenue_3=60, gross_profit=84, operating_cash_flow=40, capex=10, research=18,
                orders=240, deferred_revenue=12, stock_pay=6)
    assert found["rule_of_40"] == pytest.approx(0.20 + 0.25)
    assert found["gross_margin"] == pytest.approx(0.70)
    assert found["research"] == pytest.approx(0.15)
    assert found["orders"] == pytest.approx(2.0)
    assert found["deferred_revenue"] == pytest.approx(0.10)
    assert found["stock_pay"] == pytest.approx(0.05)
    assert found["revenue_growth_3y"] == pytest.approx(2 ** (1 / 3) - 1)


def test_health_care():
    found = one("Healthcare", revenue=200, revenue_3=140, research=30, research_1=20, research_2=10, research_3=10, goodwill=50,
                total_assets=400, operating_income=40, depreciation=10, long_term_debt=100)
    assert found["growth_per_research"] == pytest.approx(60 / 40)
    assert found["goodwill"] == pytest.approx(0.125)
    assert found["debt_to_ebitda"] == pytest.approx(2.0)
    assert "largest_line" not in found  # comes from the annual report, not from this table


def test_banks():
    found = one(sm.BANKS, net_interest=30, other_income=20, running_costs=30, total_assets=1100, total_assets_1=900, net_common=12,
                net_income=13, equity=110, equity_1=100, goodwill=5, goodwill_1=5, intangibles=3, intangibles_1=3, preferred=2, preferred_1=2,
                loans=600, allowance=9, deposits=800, market_cap=150)
    assert found["interest_margin"] == pytest.approx(0.03)
    assert found["efficiency"] == pytest.approx(0.60)
    assert found["rotce"] == pytest.approx(12 / 95)
    assert found["price_to_tangible"] == pytest.approx(1.5)
    assert found["allowance"] == pytest.approx(0.015)
    assert found["loans_to_deposits"] == pytest.approx(0.75)


def test_insurers():
    found = one(sm.INSURERS, premiums=100, claims=60, insurance_costs=90, investment_income=11, revenue=110, equity=50, market_cap=75)
    assert found["claims"] == pytest.approx(0.60)
    assert found["insurance_costs"] == pytest.approx(0.30)
    assert found["investment_income"] == pytest.approx(0.10)
    assert found["price_to_book"] == pytest.approx(1.5)


def test_shops():
    found = one("Consumer Discretionary", cost_of_revenue=300, revenue=440, revenue_1=400, inventory=66, inventory_1=54, operating_income=40,
                depreciation=10, long_term_debt=80, leases_long=15, leases_due=5)
    assert found["inventory_turnover"] == pytest.approx(5.0)
    assert found["inventory_growth"] == pytest.approx(66 / 54 - 1 - 0.10)
    assert found["debt_with_leases"] == pytest.approx(2.0)


def test_staples_swing_needs_every_year():
    figures = dict(revenue=100, gross_profit=40, revenue_1=100, gross_profit_1=38, revenue_2=100, gross_profit_2=43, revenue_3=100)
    assert pd.isna(one("Consumer Staples", **figures)["gross_margin_swing"])
    assert one("Consumer Staples", **figures, gross_profit_3=41)["gross_margin_swing"] == pytest.approx(0.05)


def test_industrials():
    found = one("Industrials", revenue=100, orders=250, orders_1=220, capex=6, depreciation=5, receivables=15, inventory=10)
    assert found["orders"] == pytest.approx(2.5)
    assert found["new_orders"] == pytest.approx(1.3)
    assert found["capex_to_depreciation"] == pytest.approx(1.2)
    assert found["working_capital"] == pytest.approx(0.25)


def test_utilities_and_real_estate():
    power = one("Utilities", net_ppe=110, net_ppe_1=100, net_income=15, dividends_paid=10, operating_income=30, interest_expense=10)
    assert power["asset_growth"] == pytest.approx(0.10)
    assert power["dividend_cover"] == pytest.approx(1.5)
    assert power["coverage"] == pytest.approx(3.0)
    trust = one("Real Estate", revenue=100, net_income=30, depreciation=25, property_gains=5, dividends_paid=40, market_cap=1000,
                diluted_shares=11, diluted_shares_1=10, net_income_1=20, depreciation_1=20)
    assert trust["ffo_margin"] == pytest.approx(0.50)
    assert trust["price_to_ffo"] == pytest.approx(20)
    assert trust["ffo_payout"] == pytest.approx(0.80)
    assert trust["ffo_growth"] == pytest.approx((50 / 11) / (40 / 10) - 1)


def test_missing_stays_missing():
    for scheme in sm.SCHEMES:
        assert sm.compute(pd.DataFrame([{"revenue_0": 0.0}]), scheme).isna().all(axis=None), scheme
    assert pd.isna(one("Energy", long_term_debt=10, operating_income=-5, depreciation=2)["debt_to_ebitda"])  # not a negative multiple
    assert pd.isna(one("Communication Services", revenue=10)["capex"])
    assert one("Communication Services", revenue=10, spending=2)["capex"] == pytest.approx(0.2)


def test_operating_result_is_built_when_the_line_is_missing():
    found = one("Energy", revenue=100, net_income=10, income_tax=4, interest_expense=1)
    assert found["operating_margin"] == pytest.approx(0.15)
    assert pd.isna(one("Energy", revenue=100, net_income=10, income_tax=4)["operating_margin"])


def test_rating_figures_did_not_change():
    row = pd.DataFrame([{"revenue_0": 100, "cost_of_revenue_0": 60, "total_assets_0": 200, "long_term_debt_0": 20, "current_debt_0": 5}])
    found = rating.compute_metrics(row).iloc[0]
    assert found["gross_profitability"] == pytest.approx(0.2) and found["debt_to_assets"] == pytest.approx(0.125)
    assert "debt_0" not in row


# ---------------------------------------------------------------------------
# One company
# ---------------------------------------------------------------------------
def test_company_by_year_and_price_only_today():
    years = {y: {"Revenues": 100 + 10 * i, "NetIncomeLoss": 10, "OperatingIncomeLoss": 20 - 2 * i, "DepreciationDepletionAndAmortization": 5,
                 "LongTermDebt": 50, "NetCashProvidedByUsedInOperatingActivities": 30, "PaymentsToAcquirePropertyPlantAndEquipment": 10}
             for i, y in enumerate(range(2019, 2026))}
    found = sm.company_metrics(annual(years), "Energy", market_cap=400)
    assert [d.year for d in found.index] == list(range(2019, 2026))
    assert found["fcf_yield"].iloc[-1] == pytest.approx(0.05) and found["fcf_yield"].iloc[:-1].isna().all()
    assert found["debt_in_worst_year"].iloc[3:].isna().iloc[0] and found["debt_in_worst_year"].iloc[-1] == pytest.approx(50 / 13)
    assert found["capex_to_depreciation"].iloc[-1] == pytest.approx(2.0)


def test_debt_slip_of_one_year_is_left_out():
    years = {y: {"Revenues": 100, "NetIncomeLoss": 10, "OperatingIncomeLoss": 20, "DepreciationDepletionAndAmortization": 5, "LongTermDebt": debt,
                 "NetCashProvidedByUsedInOperatingActivities": 30}
             for y, debt in zip(range(2021, 2026), (100, 2, 110, 60, 50))}
    found = sm.company_metrics(annual(years), "Real Estate")["debt_to_ebitda"]
    assert found.isna().tolist() == [False, True, False, False, False]


def test_company_without_reports():
    assert sm.company_metrics(AnnualFacts([]), "Technology").empty


# ---------------------------------------------------------------------------
# The sector
# ---------------------------------------------------------------------------
def snapshot(**columns):
    size = len(next(iter(columns.values())))
    base = {"cik": range(1, size + 1), "sector": ["Technology"] * size, "secondary_class": [False] * size, "illiquid": [False] * size,
            "no_fundamentals": [False] * size, "fiscal_year_end": ["2025-12-31"] * size}
    return pd.DataFrame({**base, **columns}, index=pd.Index([f"S{i}" for i in range(size)], name="symbol"))


def test_median_needs_five_companies():
    assert sm.spread(pd.Series([1.0, 2, 3, 4, None])) is None and sm.spread(None) is None
    found = sm.spread(pd.Series([1.0, 2, 3, 4, 5, None]))
    assert (found.companies, found.low, found.median, found.high) == (5, 2, 3, 4)


def test_members_split_financials(monkeypatch):
    lists = {"Banks - Regional": ("S0",), "Banks - Diversified": ("S1",), "Insurance - Life": ("S2",)}
    monkeypatch.setattr(sm.industry, "symbols", lambda name: lists.get(name, ()))
    data = snapshot(sector=["Financials"] * 4 + ["Technology"], illiquid=[True, False, False, None, False])
    assert list(sm.members(data, sm.BANKS).index) == ["S1"]
    assert list(sm.members(data, sm.INSURERS).index) == ["S2"]
    assert list(sm.members(data, sm.OTHER_FINANCIALS).index) == ["S3"]
    assert list(sm.members(data, "Technology").index) == ["S4"]
    monkeypatch.setattr(sm.industry, "symbols", lambda name: ())
    assert sm.members(data, sm.OTHER_FINANCIALS).empty  # without the lists banks would be counted here


@pytest.mark.parametrize("end, point, period", [
    ("2025-12-31", False, "CY2025"), ("2025-06-30", False, "CY2025"), ("2026-09-26", False, "CY2026"), ("2026-01-31", False, "CY2025"),
    ("2025-12-31", True, "CY2025Q4I"), ("2026-01-31", True, "CY2025Q4I"), ("2026-02-28", True, "CY2026Q1I"), ("2025-09-27", True, "CY2025Q3I")])
def test_frame_of_a_fiscal_year(end, point, period):
    assert sm._frame_of(pd.Timestamp(end), point)[0] == period


def test_frames_only_for_periods_in_use():
    data = snapshot(fiscal_year_end=["2025-12-31"] * 99 + ["2025-06-30"])
    periods = {(s.concept, s.period) for s in sm.frame_specs(data, "Technology")}
    assert ("RevenueRemainingPerformanceObligation", "CY2025Q4I") in periods and ("RevenueRemainingPerformanceObligation", "CY2024Q4I") in periods
    assert not any(period == "CY2025Q2I" for _, period in periods)
    assert sm.frame_specs(data, "Materials") == []


def test_sector_uses_the_figures_of_its_frames(sectors, monkeypatch):
    data = snapshot(revenue_0=[100.0] * 6)
    rows = [(i, "2025-12-31", 10.0 * i) for i in range(1, 7)]
    asked = []

    def fetch(spec):
        asked.append(spec)
        return rows if spec.concept == "ResearchAndDevelopmentExpense" and spec.period == "CY2025" else []

    monkeypatch.setattr(sources, "fetch_frame", fetch)
    today = date(2026, 6, 1)
    wanted = sm.missing_frames(data, "Technology", today)
    assert sm.refresh(data, "Technology", today)["frames_failed"] == 0
    assert len(asked) == wanted > 0
    found = sm.sector_metrics(data, "Technology")
    assert found["research"].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    spreads = sm.spreads(found)
    assert spreads["research"].median == pytest.approx(0.35) and "orders" not in spreads


def test_universe_refresh_still_takes_its_own_frames(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(sources, "fetch_frame", lambda spec: asked.append(spec) or [])
    today = date(2026, 12, 1)
    assert build.refresh_frames(UniverseStore(tmp_path / "u.db"), today)["frames_due"] == len(sources.frame_specs(today)) == len(asked)


# ---------------------------------------------------------------------------
# Typed in by hand
# ---------------------------------------------------------------------------
def test_typed_figures_keep_day_and_source(user_dir):
    si.add("jpm", sm.BANKS, "tier1", "14.1", date(2026, 3, 31), "10-Q,  page 12")
    si.add("JPM", sm.BANKS, "tier1", 14.5, date(2026, 6, 30), "10-Q")
    newest = si.latest("JPM")["tier1"]
    assert (newest["value"], newest["date"], si.text(newest)) == (14.5, "2026-06-30", "14.5%")
    assert si.entries("JPM")[1]["source"] == "10-Q, page 12"
    si.add("JPM", sm.BANKS, "tier1", 14.6, date(2026, 6, 30), "corrected")
    assert [r["value"] for r in si.entries("JPM")] == [14.6, 14.1]
    si.delete(si.latest("JPM")["tier1"]["id"])
    assert [r["value"] for r in si.entries("JPM")] == [14.1] and si.entries("BAC") == []


@pytest.mark.parametrize("key, value, day, source, message", [
    ("tier1", "", date(2026, 1, 1), "10-K", "number"), ("tier1", 140, date(2026, 1, 1), "10-K", "between"),
    ("tier1", 14, date(2999, 1, 1), "10-K", "future"), ("tier1", 14, date(2026, 1, 1), "  ", "comes from"),
    ("stores", 14, date(2026, 1, 1), "10-K", "Unknown")])
def test_wrong_entries_are_refused(user_dir, key, value, day, source, message):
    with pytest.raises(ValueError, match=message):
        si.add("JPM", sm.BANKS, key, value, day, source)
    assert user_dir == {}


def test_units_of_typed_figures():
    assert si.text(None) == "No data"
    assert si.text({"value": 2031, "unit": "year"}) == "2031"
    assert si.text({"value": 62.5, "unit": "$ per barrel"}) == "$62.5 per barrel"
    assert si.text({"value": 2300, "unit": "stores"}) == "2,300 stores"
