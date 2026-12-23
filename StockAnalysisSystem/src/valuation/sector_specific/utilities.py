"""
Utilities valuation: regulated electric, gas and water networks, power producers, renewables.

Methods (keys of ``UtilitiesValuation.METHODS``):

* ``regulated_asset_base`` - regulated companies: the equity part of the rate base earns the
  authorised return and grows with investment for the forecast years, then at the terminal rate.
  The debt part is worth its book value; all debt of the group is deducted.
* ``dividend_discount`` - two-stage DDM (regulated companies).
* ``dcf`` - independent power producers: DCF with three power-price scenarios. They have no rate
  base and no authorised return. Regulated companies have no DCF: their free cash flow is negative
  while the rate base grows, and that growth is what the rate base method values.
* ``project_dcf`` - renewable fleets, from the energy model.
* ``relative`` - EV/EBITDA, P/E and EV/Sales of the industry.

The weights are a judgement; they are not fitted to market prices.
"""

from typing import Any, Dict

from StockAnalysisSystem.src.utils.financial_data import cagr, safe_divide
from StockAnalysisSystem.src.valuation.sector_specific.common import (
    ValuationContext,
    average_margin,
    clip,
    common_derivations,
    core_parameters,
    dividend_discount,
    equity_bridge,
    floor_tax_rate,
    growth_path,
    merge_defaults,
    multiple_parameters,
    not_applicable,
    percent_param,
    price_scenario_dcf,
    series_by_period,
    standard_multiples,
    subsector_multiple_defaults,
)
from StockAnalysisSystem.src.valuation.sector_specific.energy_sector import EnergySectorValuation

#: (EV/EBITDA, P/E, EV/Sales), Damodaran, US companies, January 2026 (see materials.py for the source).
_BENCHMARK_MULTIPLES = {
    "regulated_electric": (13.7, 20.5, 5.3),  # Utility (General)
    "regulated_gas": (13.7, 20.5, 5.3),       # Utility (General)
    "regulated_water": (14.1, 20.2, 7.2),     # Utility (Water)
    "diversified": (13.7, 20.5, 5.3),         # Utility (General)
    "independent_power": (12.4, 21.0, 4.7),   # Power
    "renewables": (13.4, 26.0, 7.9),          # Green & Renewable Energy
}
_REGULATED = ["regulated_electric", "regulated_gas", "regulated_water", "diversified"]
#: Growth of net PP&E taken from the accounts is kept inside this range.
_RATE_BASE_GROWTH_RANGE = (0.02, 0.08)


class UtilitiesValuation(EnergySectorValuation):
    """Valuation model for the Utilities sector."""

    SECTOR = "Utilities"
    SUBSECTORS = {
        "regulated_electric": "Regulated Electric",
        "regulated_gas": "Regulated Gas",
        "regulated_water": "Regulated Water",
        "diversified": "Diversified Utilities",
        "independent_power": "Independent Power Producers",
        "renewables": "Renewable Power",
    }
    METHODS = {
        "regulated_asset_base": "Regulated Asset Base",
        "dividend_discount": "Dividend Discount Model",
        "dcf": "DCF with Power Price Scenarios",
        "project_dcf": "Renewable Fleet DCF",
        "relative": "Relative Valuation (EV/EBITDA, P/E, EV/Sales)",
    }
    SUBSECTOR_METHODS = {**{key: ["regulated_asset_base", "dividend_discount", "relative"] for key in _REGULATED},
                         "independent_power": ["dcf", "relative"], "renewables": ["project_dcf", "relative"]}
    DEFAULT_METHOD_WEIGHTS = {"regulated_asset_base": 0.5, "dividend_discount": 0.25, "relative": 0.25}
    SUBSECTOR_WEIGHTS = {"independent_power": {"dcf": 0.6, "relative": 0.4},
                         "renewables": {"project_dcf": 0.6, "relative": 0.4}}
    PARAMETERS = {
        **core_parameters(discount_default=0.07, terminal_default=0.02, years_default=10),
        **multiple_parameters(),
        "allowed_roe": percent_param(
            "Authorised return on equity", 0.07, 0.12, 0.0975,
            "Return approved by the state commissions. Default: US average of general rate cases, 12 months to "
            "September 2026 (S&P Global RRA: electric 9.75 %, gas 9.66 %). See the annual report for the company's own.",
            _REGULATED, step=0.0005),
        "authorized_equity_ratio": percent_param(
            "Authorised equity ratio", 0.35, 0.65, 0.505,
            "Equity share of the rate base in rate cases. Default: US average of 2025 (electric 50.5 %, gas 50.1 %).",
            _REGULATED, step=0.005),
        "rate_base_growth": percent_param(
            "Rate base growth", 0.0, 0.12, 0.05,
            "Yearly growth during the forecast. Default: past growth of net PP&E, between 2 % and 8 %. "
            "Companies publish their own plan.", _REGULATED, step=0.005),
        "cost_of_equity": percent_param(
            "Cost of equity", 0.04, 0.20, 0.08, "Discount rate for regulated equity and dividends (CAPM default).",
            _REGULATED),
        "normalized_margin": percent_param(
            "Normalised EBIT margin", 0.0, 0.60, 0.20, "Average operating margin of all years.",
            ["independent_power"], step=0.005),
        "price_swing": percent_param(
            "Power price swing", 0.0, 0.4, 0.10,
            "Low and high scenarios of the DCF: selling prices this much below and above today's, costs unchanged.",
            ["independent_power"], step=0.01),
        "capacity_factor": EnergySectorValuation.PARAMETERS["capacity_factor"],
        "ppa_coverage": EnergySectorValuation.PARAMETERS["ppa_coverage"],
    }
    SUBSECTOR_PARAMETER_DEFAULTS = merge_defaults(
        subsector_multiple_defaults(_BENCHMARK_MULTIPLES),
        {key: {"terminal_growth": 0.02} for key in _BENCHMARK_MULTIPLES},
        {key: {"forecast_years": 10} for key in [*_REGULATED, "renewables"]},
        {"regulated_gas": {"allowed_roe": 0.0965, "authorized_equity_ratio": 0.50}},
    )
    SUBSECTOR_KEYWORDS = (
        ("independent_power", ("independent power", "power producer")),
        ("renewables", ("renewable", "solar", "wind")),
        ("regulated_water", ("water",)),
        ("diversified", ("diversified", "multi-utilit")),
        ("regulated_gas", ("gas",)),
        ("regulated_electric", ("electric", "utilit")),
    )
    SUBSECTOR_ALIASES = {"utilities": "regulated_electric", "utility": "regulated_electric",
                         "regulated": "regulated_electric", "ipp": "independent_power", "renewable": "renewables"}
    EXTRA_INPUTS = ()

    def _fallback_subsector(self, company_info: Dict[str, Any], financial_data: Dict[str, Any]) -> str:
        return "regulated_electric"

    def _sector_for_subsector(self, subsector: str) -> str:
        return "Utilities"

    def _enrich_context(self, ctx: ValuationContext) -> None:
        if ctx.subsector == "independent_power":
            floor_tax_rate(ctx)

    def _method_runners(self):
        return {"regulated_asset_base": self._regulated_asset_base, "dividend_discount": dividend_discount,
                "dcf": price_scenario_dcf, "project_dcf": self._project_dcf, "relative": self._relative}

    def _parameter_derivations(self, ctx: ValuationContext):
        return {
            **common_derivations(ctx),
            # Past revenue growth is mostly the fuel and power price; it is not extrapolated.
            "revenue_growth": lambda: ctx.params["terminal_growth"],
            "normalized_margin": lambda: average_margin(ctx, "ebit"),
            "rate_base_growth": lambda: clip(cagr(series_by_period(ctx.balance, "net_ppe")), *_RATE_BASE_GROWTH_RANGE),
        }

    # ------------------------------------------------------------------
    # Methods
    # ------------------------------------------------------------------
    @staticmethod
    def _relative(ctx: ValuationContext) -> Dict[str, Any]:
        if ctx.subsector == "independent_power":
            # Power producers resell fuel and power at very different margins: EV/Sales says little.
            return standard_multiples(ctx, weights=(0.5, 0.5, 0.0))
        return standard_multiples(ctx)

    @staticmethod
    def _regulated_asset_base(ctx: ValuationContext) -> Dict[str, Any]:
        """
        Rate base = net PP&E - deferred taxes (regulators treat them as cost-free funding).
        Equity E = rate base x authorised equity ratio; each year pays ROE x E less the equity
        needed for growth; after the forecast E is worth E x (ROE - g) / (Ke - g).
        """
        net_ppe = ctx.latest("balance_sheet", "net_ppe")
        if not net_ppe or net_ppe <= 0:
            return not_applicable("Net PP&E (rate base proxy) is not available.")
        deferred_tax = max(ctx.latest("balance_sheet", "deferred_tax_liabilities") or 0.0, 0.0)
        rate_base = net_ppe - deferred_tax
        if rate_base <= 0:
            return not_applicable("Deferred taxes exceed net PP&E.")
        ratio, roe = ctx.params["authorized_equity_ratio"], ctx.params["allowed_roe"]
        ke = ctx.params.get("cost_of_equity") or ctx.cost_of_capital["cost_of_equity"]
        growth, terminal, years = ctx.params["rate_base_growth"], ctx.params["terminal_growth"], ctx.params["forecast_years"]
        if ke <= terminal:
            raise ValueError(f"Cost of equity ({ke:.2%}) must exceed terminal growth ({terminal:.2%})")
        opening = regulated_equity = rate_base * ratio
        present_value, projections = 0.0, []
        for year, g in enumerate(growth_path(growth, growth, years), start=1):
            payout = opening * (roe - g)  # negative = new shares are needed
            present_value += payout / (1 + ke) ** year
            projections.append({"year": year, "opening_equity": opening, "earnings": opening * roe, "payout": payout})
            opening *= 1 + g
        terminal_value = opening * (roe - terminal) / (ke - terminal)
        equity_part = present_value + terminal_value / (1 + ke) ** years
        bridge = equity_bridge(rate_base * (1 - ratio) + equity_part, ctx.capital, ctx.investments)
        return {
            **bridge, "value_per_share": ctx.per_share(bridge["equity_value"]), "net_ppe": net_ppe,
            "deferred_tax_liabilities": deferred_tax, "rate_base": rate_base, "authorized_equity_ratio": ratio,
            "regulated_equity": regulated_equity, "value_of_regulated_equity": equity_part,
            "premium_to_regulated_equity": equity_part / regulated_equity, "allowed_roe": roe,
            "rate_base_growth": growth, "terminal_growth": terminal, "forecast_years": years, "cost_of_equity": ke,
            "projections": projections,
            "earned_roe": safe_divide(ctx.latest("income_statement", "net_income"),
                                      ctx.latest("balance_sheet", "total_equity")),
            "note": "Rate base is estimated as net PP&E less deferred taxes. It includes plant under construction "
                    "and any unregulated plant.",
        }
