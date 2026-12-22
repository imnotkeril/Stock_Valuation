"""
Materials valuation: chemicals, metals and mining, steel, building materials, paper and packaging.

Methods (keys of ``MaterialsValuation.METHODS``):

* ``dcf`` - DCF on the average operating margin of all years. Growth is paid for with new capital
  (revenue added x capital per dollar of revenue), so a mine or plant under construction does not
  turn the forecast negative. Three selling-price scenarios (25 / 50 / 25 %).
* ``mine_nav`` - miners: after-tax cash flow over the remaining mine life, no terminal value.
* ``replacement_value``, ``earnings_power`` - as in the manufacturing model. Earnings power is a
  perpetuity, so miners do not use it.
* ``relative`` - EV/EBITDA, P/E and EV/Sales of the industry on the latest year. The benchmark
  multiples are measured on the latest year too, so mid-cycle earnings would not match them.
* ``dividend_discount`` - two-stage DDM for specialty chemicals and building materials.

The weights are a judgement; they are not fitted to market prices.
"""

from typing import Any, Dict, Optional, Tuple

from StockAnalysisSystem.src.valuation.sector_specific.common import (
    ValuationContext,
    average_margin,
    common_derivations,
    core_parameters,
    equity_bridge,
    growth_path,
    latest_metric,
    merge_defaults,
    multiple_parameters,
    not_applicable,
    number_param,
    percent_param,
    run_revenue_dcf,
    subsector_multiple_defaults,
)
from StockAnalysisSystem.src.valuation.sector_specific.manufacturing import ManufacturingSectorValuation

#: (EV/EBITDA, P/E, EV/Sales), Damodaran, US companies, January 2026: EV/EBITDA of firms with
#: positive EBITDA, market cap / net income of profitable firms, EV/Sales.
#: https://pages.stern.nyu.edu/~adamodar/New_Home_Page/data.html (vebitda, pedata, psdata)
_BENCHMARK_MULTIPLES = {
    "specialty_chemicals": (13.4, 23.2, 2.7),  # Chemical (Specialty)
    "commodity_chemicals": (8.6, 18.4, 0.9),   # Chemical (Basic)
    "building_materials": (16.8, 25.8, 3.2),   # Construction Supplies
    "precious_metals": (10.7, 18.6, 6.0),      # Precious Metals
    "metals_mining": (11.4, 29.5, 4.0),        # Metals & Mining
    "steel": (11.6, 24.1, 1.2),                # Steel
    "paper_packaging": (9.7, 13.9, 1.6),       # Packaging & Container
}
_MINERS = ("precious_metals", "metals_mining")
#: Producers whose selling price is set by the market.
_COMMODITY = (*_MINERS, "steel", "commodity_chemicals")
#: US federal corporate tax rate. A loss or one-off credit in the latest year is not a long-run rate.
_MIN_TAX_RATE = 0.21
_SCENARIOS = (("Low price", -1, 0.25), ("Base", 0, 0.50), ("High price", 1, 0.25))


class MaterialsValuation(ManufacturingSectorValuation):
    """Valuation model for the Materials sector."""

    SECTOR = "Materials"
    SUBSECTORS = {
        "specialty_chemicals": "Specialty Chemicals & Industrial Gases",
        "commodity_chemicals": "Commodity Chemicals & Fertilisers",
        "building_materials": "Building Materials",
        "precious_metals": "Gold, Silver & Precious Metals",
        "metals_mining": "Copper, Aluminium & Other Mining",
        "steel": "Steel",
        "paper_packaging": "Paper, Wood & Packaging",
    }
    METHODS = {**ManufacturingSectorValuation.METHODS, "dcf": "DCF with Price Scenarios", "mine_nav": "Mine NAV"}
    _STABLE_METHODS = ["dcf", "relative", "earnings_power", "replacement_value", "dividend_discount", "sum_of_parts"]
    _CYCLICAL_METHODS = ["dcf", "relative", "replacement_value", "earnings_power", "sum_of_parts"]
    _MINER_METHODS = ["mine_nav", "dcf", "relative", "replacement_value", "sum_of_parts"]
    SUBSECTOR_METHODS = {
        "specialty_chemicals": _STABLE_METHODS, "building_materials": _STABLE_METHODS,
        "paper_packaging": _STABLE_METHODS, "commodity_chemicals": _CYCLICAL_METHODS, "steel": _CYCLICAL_METHODS,
        "precious_metals": _MINER_METHODS, "metals_mining": _MINER_METHODS,
    }
    DEFAULT_METHOD_WEIGHTS = {"dcf": 0.4, "relative": 0.3, "earnings_power": 0.1, "replacement_value": 0.1,
                              "dividend_discount": 0.1, "sum_of_parts": 0.15}
    _CYCLICAL_WEIGHTS = {"dcf": 0.35, "relative": 0.3, "replacement_value": 0.2, "earnings_power": 0.15,
                         "sum_of_parts": 0.15}
    _MINER_WEIGHTS = {"mine_nav": 0.4, "dcf": 0.2, "relative": 0.3, "replacement_value": 0.1, "sum_of_parts": 0.15}
    SUBSECTOR_WEIGHTS = {"commodity_chemicals": _CYCLICAL_WEIGHTS, "steel": _CYCLICAL_WEIGHTS,
                         "precious_metals": _MINER_WEIGHTS, "metals_mining": _MINER_WEIGHTS}
    PARAMETERS = {
        **ManufacturingSectorValuation.PARAMETERS,
        **core_parameters(discount_default=0.09, terminal_default=0.01, years_default=5),
        **multiple_parameters(),
        "price_swing": percent_param(
            "Selling price swing", 0.0, 0.4, 0.05,
            "Low and high scenarios of the DCF: selling prices this much below and above today's, costs unchanged.",
            step=0.01),
        "commodity_price_change": percent_param(
            "Long-term metal price vs. today", -0.5, 0.5, 0.0,
            "Mine NAV: change of the realised price from the latest year, costs unchanged.",
            list(_MINERS), step=0.05),
        "mine_life": number_param(
            "Remaining mine life (years)", 5, 40, 20,
            "Reserves divided by yearly production, from the reserve table of the annual report. "
            "The default is an assumption.", list(_MINERS), step=1, kind="int"),
    }
    SUBSECTOR_PARAMETER_DEFAULTS = merge_defaults(
        subsector_multiple_defaults(_BENCHMARK_MULTIPLES),
        {"specialty_chemicals": {"terminal_growth": 0.02}, "building_materials": {"terminal_growth": 0.02},
         "commodity_chemicals": {"price_swing": 0.10}, "steel": {"price_swing": 0.10},
         "precious_metals": {"price_swing": 0.20, "replacement_cost_factor": 1.8},
         "metals_mining": {"price_swing": 0.20, "replacement_cost_factor": 1.8}},
    )
    SUBSECTOR_KEYWORDS = (
        ("precious_metals", ("gold", "silver", "precious")),
        ("steel", ("steel", "coking coal")),
        ("metals_mining", ("copper", "aluminum", "aluminium", "mining", "metals", "lithium", "uranium")),
        ("building_materials", ("building materials", "construction materials", "aggregates", "cement")),
        ("paper_packaging", ("packaging", "paper", "lumber", "wood", "forest", "containers")),
        ("specialty_chemicals", ("specialty", "industrial gas")),
        ("commodity_chemicals", ("agricultural inputs", "fertilizer", "chemical")),
    )
    SUBSECTOR_ALIASES = {"chemicals": "specialty_chemicals", "mining": "metals_mining", "gold": "precious_metals",
                         "packaging": "paper_packaging", "materials": "specialty_chemicals"}
    SOTP_SEGMENTS = ("Core materials", "Specialty products")

    def _fallback_subsector(self, company_info: Dict[str, Any], financial_data: Dict[str, Any]) -> str:
        return "specialty_chemicals"

    def _sector_for_subsector(self, subsector: str) -> str:
        return "Materials"

    def _method_runners(self):
        return {**super()._method_runners(), "dcf": self._scenario_dcf, "mine_nav": self._mine_nav}

    def _parameter_derivations(self, ctx: ValuationContext):
        derived = {**common_derivations(ctx), "normalized_margin": lambda: average_margin(ctx, "ebit")}
        if ctx.subsector in _COMMODITY:
            # Past growth is mostly the metal or product price; it is not extrapolated.
            derived["revenue_growth"] = lambda: ctx.params["terminal_growth"]
        return derived

    def _enrich_context(self, ctx: ValuationContext) -> None:
        if ctx.tax_rate < _MIN_TAX_RATE:
            ctx.note(f"The effective tax rate ({ctx.tax_rate:.0%}) is below the US federal rate; "
                     f"{_MIN_TAX_RATE:.0%} is used for the forecast.")
            ctx.tax_rate = _MIN_TAX_RATE

    # ------------------------------------------------------------------
    # Methods
    # ------------------------------------------------------------------
    @staticmethod
    def _mid_cycle(ctx: ValuationContext) -> Tuple[Optional[float], Optional[float]]:
        """Latest revenue and the average operating margin of all years."""
        return latest_metric(ctx, "revenue"), ctx.params.get("normalized_margin")

    def _scenario_dcf(self, ctx: ValuationContext) -> Dict[str, Any]:
        revenue, margin = self._mid_cycle(ctx)
        if not revenue or revenue <= 0 or margin is None:
            return not_applicable("Revenue and an operating margin are required.")
        rate, terminal, years = ctx.params["discount_rate"], ctx.params["terminal_growth"], ctx.params["forecast_years"]
        growth, swing = ctx.params["revenue_growth"], ctx.params["price_swing"]
        path = growth_path(growth, terminal, years)
        working_capital = (ctx.latest("balance_sheet", "working_capital") or 0.0) - ctx.capital["cash"]
        capital = (ctx.latest("balance_sheet", "net_ppe") or 0.0) + max(working_capital, 0.0)

        scenarios, base = [], {}
        for name, direction, weight in _SCENARIOS:
            price = 1 + direction * swing
            sales = revenue * price
            ebit_margin = (margin + direction * swing) / price  # costs do not move with the price
            after_tax = ebit_margin * (1 - ctx.tax_rate) if ebit_margin > 0 else ebit_margin
            margins = [after_tax - max(g, 0.0) / (1 + g) * capital / sales for g in path]
            dcf = run_revenue_dcf(sales, path, margins, rate, terminal)
            bridge = equity_bridge(dcf["enterprise_value"], ctx.capital)
            # Shareholders cannot lose more than the shares: the value of a scenario is at least zero.
            equity = max(bridge["equity_value"], 0.0)
            scenarios.append({"scenario": name, "price_change": direction * swing, "weight": weight,
                              "ebit_margin": ebit_margin, "enterprise_value": dcf["enterprise_value"],
                              "equity_value": equity, "value_per_share": ctx.per_share(equity)})
            if direction == 0:
                base = {**dcf, **bridge}
        equity = sum(s["equity_value"] * s["weight"] for s in scenarios)
        if equity <= 0:
            return not_applicable("The mid-cycle cash flow does not cover the debt in any price scenario.",
                                  scenarios=scenarios)
        return {
            **base, "equity_value": equity, "value_per_share": ctx.per_share(equity), "scenarios": scenarios,
            "discount_rate": rate, "terminal_growth": terminal, "revenue_growth": growth, "forecast_years": years,
            "base_revenue": revenue, "normalized_margin": margin, "price_swing": swing,
            "capital_per_revenue": capital / revenue,
            "note": "Operating margin is the average of all years. Maintenance capex is taken equal to depreciation; "
                    "added revenue needs capital at today's ratio. The forecast shown is the base scenario.",
        }

    def _mine_nav(self, ctx: ValuationContext) -> Dict[str, Any]:
        revenue, margin = self._mid_cycle(ctx)
        if not revenue or revenue <= 0 or margin is None:
            return not_applicable("Revenue and an operating margin are required.")
        change, life, rate = ctx.params["commodity_price_change"], ctx.params["mine_life"], ctx.params["discount_rate"]
        ebit = revenue * (margin + change)
        if ebit <= 0:
            return not_applicable("Operating profit is not positive at this metal price.")
        annual = ebit * (1 - ctx.tax_rate)
        annuity = (1 - (1 + rate) ** -life) / rate
        bridge = equity_bridge(annual * annuity, ctx.capital)
        return {
            **bridge, "value_per_share": ctx.per_share(bridge["equity_value"]), "annual_cash_flow": annual,
            "normalized_margin": margin, "commodity_price_change": change, "mine_life": life, "discount_rate": rate,
            "annuity_factor": annuity,
            "note": "Production stays flat until the reserves are used up; sustaining capex is taken equal to "
                    "depreciation. Enter the mine life from the annual report.",
        }
