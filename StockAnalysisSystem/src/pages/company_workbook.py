"""
Workbook of one company in Excel with live formulas and no macros (SPEC F71).

Ten years of statements, ratios, a forecast of three linked statements, the cash flow model of the DCF tab, similar
companies and three scenarios. Banks and insurers get the excess return model and a short forecast instead: their debt is
raw material, not financing. Blue cells are inputs; everything else follows from them, and the sheet "Checks" says whether
the forecast balances and whether the model still equals the application. Nothing here feeds the fair value.

:func:`load` collects the data with the functions of the pages, :func:`build` writes the file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from io import BytesIO
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name

from StockAnalysisSystem.src.models import red_flags as rf
from StockAnalysisSystem.src.models import scenarios as sc
from StockAnalysisSystem.src.models.returns_on_capital import ALL, fiscal_years
from StockAnalysisSystem.src.pages import dossier
from StockAnalysisSystem.src.pages.company_analysis.dcf_workbook import add_dcf
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import (
    dcf_projection,
    get_statement,
    item_series,
    market_snapshot,
)
from StockAnalysisSystem.src.pages.company_analysis.rating_panel import find_rating
from StockAnalysisSystem.src.pages.company_analysis.scenarios_panel import company_scenarios
from StockAnalysisSystem.src.pages.company_analysis.valuation import default_dcf
from StockAnalysisSystem.src.pages.comparison.peer_passports import similar_by_figures
from StockAnalysisSystem.src.scoring.metrics import with_debt_and_gross_profit
from StockAnalysisSystem.src.scoring.validation import split_factor
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.financial_data import to_float
from StockAnalysisSystem.src.utils.point_in_time import split_series
from StockAnalysisSystem.src.utils.sheet_math import (
    NONE,
    Page,
    X,
    average,
    count,
    given,
    least,
    median,
    most,
    number,
    rounded,
    share,
    total,
    when,
)
from StockAnalysisSystem.src.valuation.timing import flow_timing

YEARS = 10
MILLION = 1e6
#: A figure of the application and one of the statements that differ by less than this are the same figure
SAME_AMOUNT = 1e3
GROWTH_LIMITS = (-0.05, 0.25)

#: Item of ``models.red_flags`` -> label
STATEMENTS: Dict[str, Dict[str, str]] = {
    "Income statement": {
        "revenue": "Revenue", "cost_of_revenue": "Cost of revenue", "gross_profit": "Gross profit", "rd_expense": "Research and development",
        "sga_expense": "Selling, general and administrative", "operating_income": "Operating income", "interest_expense": "Interest expense",
        "pretax_income": "Profit before tax", "tax_provision": "Income tax", "net_income": "Net income",
        "depreciation": "Depreciation and amortization", "stock_based_compensation": "Stock-based compensation",
        "diluted_shares": "Diluted shares after later splits, millions"},
    "Balance sheet": {
        "cash": "Cash", "short_term_investments": "Short-term investments", "receivables": "Receivables", "inventory": "Inventory",
        "current_assets": "Current assets", "net_ppe": "Property, plant and equipment", "goodwill": "Goodwill", "total_assets": "Total assets",
        "current_liabilities": "Current liabilities", "current_borrowings": "Borrowings due within a year", "debt": "Borrowings without leases",
        "preferred_stock": "Preferred stock", "minority_interest": "Minority interest", "total_equity": "Shareholders' equity"},
    "Cash flow": {
        "operating_cash_flow": "Operating cash flow", "capital_expenditure": "Capital expenditure", "free_cash_flow": "Free cash flow",
        "dividends_paid": "Dividends paid", "share_repurchases": "Share repurchases"},
}
ITEMS = [item for group in STATEMENTS.values() for item in group if item != "free_cash_flow"]
#: Sources disagree on the sign of these
SPENT = ("interest_expense", "capital_expenditure", "dividends_paid", "share_repurchases")

#: Ratios that mean nothing for a bank or an insurer: its interest is the cost of its goods and its debt its raw material
NOT_FOR_LENDERS = {"operating_profit", "gross_margin", "rd", "sga", "margin", "other_income", "minority", "capital", "after_tax", "roic", "turnover", "cash_margin", "cash_profit",
                   "capex", "wear", "sbc", "current", "gearing", "debt_years", "cover", "receivable_days", "inventory_days"}
STYLES = {"price": "#,##0.00", "pct": "0.0%", "pct2": "0.00%", "x": "0.00", "int": "0", "dollars": "#,##0", "text": "General"}


@dataclass
class Inputs:
    """Everything the workbook is made of. Amounts are dollars."""

    ticker: str
    name: str
    sector: str
    years: pd.DataFrame  # item x fiscal year end, oldest first
    second_source: pd.DataFrame  # the same shape: True where the figure is not from a filing
    reports: Dict[pd.Timestamp, Any] = field(default_factory=dict)
    price: Optional[float] = None
    fair_value: Optional[float] = None
    dcf: Dict[str, Any] = field(default_factory=dict)  # valuation.default_dcf
    excess: Dict[str, Any] = field(default_factory=dict)  # result of the excess return method, for lenders
    lender: bool = False
    scenarios: Optional[sc.Scenarios] = None
    tax_rate: float = 0.21
    peers: pd.DataFrame = field(default_factory=pd.DataFrame)  # rows of the universe, the company first
    peers_as_of: str = ""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load(ticker: str) -> Inputs:
    """The figures of the pages; :class:`LookupError` without data on the company."""
    c = dossier.load(ticker)
    rows, second = _annual(c)
    if rows.empty:
        raise LookupError(f"No annual statements are available for {ticker}.")
    snapshot = market_snapshot(c.financial_data, c.info, c.prices)
    dcf = default_dcf(c.financial_data, c.info, snapshot)
    methods = c.base.get("valuation_methods") or {}
    cards, symbol, _ = find_rating(ticker)
    peers = pd.DataFrame()
    if symbol is not None:
        peers = with_debt_and_gross_profit(cards.loc[[symbol, *(s for s, _ in similar_by_figures(ticker))]])
    return Inputs(
        ticker, str(c.info.get("name") or ticker), c.sector, rows, second,
        {r.end: r for r in c.figures.sec.reports(ALL) if r.annual}, c.price, c.fair, dcf,
        (methods.get("excess_return") or {}) if c.lender else {}, c.lender, company_scenarios(*c.args),
        float(dcf["components"]["tax_rate"]), peers)


def _shares_of_today(c: dossier.Company, end: pd.Timestamp, splits: pd.Series) -> Optional[float]:
    """Diluted shares of a fiscal year after the splits since the filing."""
    found = c.facts.dated(rf.CONCEPTS["diluted_shares"], end)
    return None if found is None else found[1] * float(split_factor(splits, pd.Series([pd.Timestamp(found[0])])).iloc[0])


def _annual(c: dossier.Company) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ten fiscal years, each figure from the filings, else from the annual statements."""
    paid = item_series(get_statement(c.financial_data, "cash_flow"), "stock_based_compensation").dropna()
    splits = split_series(DataLoader().get_company_extras(c.ticker).get("splits"))
    values: Dict[pd.Timestamp, Dict[str, Optional[float]]] = {}
    second: Dict[pd.Timestamp, Dict[str, bool]] = {}
    for end, sources in fiscal_years(c.figures):
        found = {item: next(((v, y.source is c.figures.yahoo) for y in sources if (v := y(item)) is not None), (None, False)) for item in ITEMS}
        near = [day for day in paid.index if abs((pd.Timestamp(day) - end).days) <= rf.SAME_YEAR_DAYS]
        found["stock_based_compensation"] = (float(paid[near[0]]), True) if near else (None, False)
        if (count_of_today := _shares_of_today(c, end, splits)) is not None:
            found["diluted_shares"] = (count_of_today, False)
        if all(found[item][0] is None for item in ("revenue", "net_income", "total_assets")):
            continue
        values[end] = {item: abs(v) if v is not None and item in SPENT else v for item, (v, _) in found.items()}
        second[end] = {item: other for item, (_, other) in found.items()}
        if len(values) == YEARS:
            break
    order = sorted(values)
    return (pd.DataFrame(values, index=ITEMS, columns=order, dtype=float), pd.DataFrame(second, index=ITEMS, columns=order).astype(bool))


# ---------------------------------------------------------------------------
# File
# ---------------------------------------------------------------------------
def build(data: Inputs) -> bytes:
    return _Writer(data).run()


class _Writer:
    """Sheets in the order they depend on each other; the order of the tabs is fixed first."""

    def __init__(self, data: Inputs):
        self.data, self._buffer = data, BytesIO()
        self.book = xlsxwriter.Workbook(self._buffer, {"in_memory": True})
        size = data.years.loc["revenue"].abs().max()
        money = "#,##0" if not size < 1e9 else "#,##0.0"
        plain = {"num_format": money, "align": "right"}
        self.formats: Dict[str, Any] = {"money": self.book.add_format(plain),
                                        "money_entry": self.book.add_format({**plain, "font_color": "#0000FF", "bg_color": "#FFF9E5"}),
                                        "money_second": self.book.add_format({**plain, "font_color": "#0000FF", "bg_color": "#FFF9E5", "italic": True})}
        for key, code in STYLES.items():
            look = {"num_format": code, **({} if key == "text" else {"align": "right"})}
            self.formats[key] = self.book.add_format(look)
            self.formats[f"{key}_entry"] = self.book.add_format({**look, "font_color": "#0000FF", "bg_color": "#FFF9E5"})
        for key, look in {"title": {"bold": True, "font_size": 14}, "note": {"italic": True, "font_color": "#666666"},
                          "wrap": {"text_wrap": True, "valign": "top"}, "head": {"bold": True, "bottom": 1},
                          "year": {"bold": True, "bottom": 1, "align": "right"}, "tall": {"bold": True, "bottom": 1, "align": "right", "text_wrap": True},
                          "answer": {"align": "right"}, "strong": {"bold": True},
                          "link": {"font_color": "#0563C1", "underline": 1}}.items():
            self.formats[key] = self.book.add_format(look)
        self.n = len(data.years.columns)
        self.checks: List[Tuple[str, X, str]] = []
        self.key_figures: List[Tuple[str, Any, str, str]] = []
        names = ["Contents", "Statements", "Ratios", "Forecast", *(["Equity"] if data.lender else ["DCF", "Sensitivity"]), "Peers", "Scenarios", "Checks"]
        self.pages = {name: Page(self.book, name, self.formats) for name in names}

    def run(self) -> bytes:
        self._statements()
        self._ratios()
        if self.data.lender:
            self._equity_model()
            self._lender_forecast()
        else:
            self._cash_model()
            self._forecast()
        self._peers()
        self._scenarios()
        self._checks()
        self._contents()
        self.book.set_calc_mode("auto")
        self.book.close()
        return self._buffer.getvalue()

    # ------------------------------------------------------------------ helpers
    def _open(self, name: str, title: str, note: str, columns: int, first: int = 46, width: float = 12) -> Page:
        page = self.pages[name]
        page.sheet.set_column(0, 0, first)
        page.sheet.set_column(1, columns, width)
        page.sheet.set_landscape()
        page.sheet.set_paper(9)
        page.sheet.fit_to_pages(1, 1)
        page.text(0, 0, f"{self.data.ticker}: {title}", "title")
        page.text(1, 0, note, "note")
        return page

    def _empty(self, page: Page, why: str) -> None:
        page.text(3, 0, f"{NONE}: {why}", "strong")

    def s(self, item: str, year: int = -1) -> X:
        """Cell of the statements; year -1 is the last one."""
        return self.pages["Statements"].at(self.row[item], year + 1 if year >= 0 else self.n + 1 + year)

    def r(self, key: str, recent: bool = True) -> X:
        """Average of a ratio over the last three years."""
        return self.pages["Ratios"].at(self.ratio[key], self.n + (1 if recent else 2))

    def _same(self, item: str, dollars: float) -> Optional[X]:
        """The cell of the statements that holds this figure of the application."""
        cell = self.s(item)
        return cell if cell.value != NONE and abs(cell.value * MILLION - dollars) < SAME_AMOUNT else None

    # ------------------------------------------------------------------ statements and ratios
    def _year_heads(self, page: Page, row: int) -> None:
        for i, end in enumerate(self.data.years.columns, start=1):
            page.text(row, i, f"{end:%Y-%m}", "year")

    def _statements(self) -> None:
        years, second = self.data.years, self.data.second_source
        page = self._open("Statements", "reported figures, USD millions",
                          "Fiscal years by the month they end in. From the annual reports filed with SEC; figures in italics come from Yahoo Finance. "
                          f"“{NONE}” means that the sources do not have the line, not that it is zero.", self.n)
        page.text(3, 0, "Fiscal year to", "head")
        self._year_heads(page, 3)
        page.text(4, 0, "Annual report")
        for i, end in enumerate(years.columns, start=1):
            report = self.data.reports.get(end)
            if report is not None and report.url:
                page.sheet.write_url(4, i, report.url, self.formats["link"], f"{report.form} {report.filed[:7]}")
            else:
                page.text(4, i, "-")
        self.row: Dict[str, int] = {}
        row = 6
        for group, items in STATEMENTS.items():
            page.text(row, 0, group, "head")
            for item, label in items.items():
                row += 1
                self.row[item] = row
                page.text(row, 0, label)
                for i, end in enumerate(years.columns):
                    if item == "free_cash_flow":
                        cash, spent = self.s("operating_cash_flow", i), self.s("capital_expenditure", i)
                        page.put(row, i + 1, given([cash, spent], cash - spent))
                        continue
                    value = to_float(years.at[item, end])
                    page.put(row, i + 1, None if value is None else value / MILLION, "money_second" if value is not None and second.at[item, end] else "money",
                             entry=not second.at[item, end])
            row += 2
        page.sheet.freeze_panes(4, 1)

    def _ratios(self) -> None:
        s, n = self.s, self.n
        page = self._open("Ratios", "ratios from the statements", "Every figure is a formula on the sheet Statements.", n)
        page.sheet.set_column(n + 1, n + 2, 14)
        page.sheet.set_column(n + 3, n + 3, 70)
        page.text(3, 0, "Fiscal year to", "head")
        self._year_heads(page, 3)
        for column, text in ((n + 1, f"Last {min(3, n)} years"), (n + 2, "All years"), (n + 3, "How it is calculated")):
            page.text(3, column, text, "year" if column < n + 3 else "head")
        self.ratio: Dict[str, int] = {}

        def here(key: str, i: int) -> X:
            return page.at(self.ratio[key], i + 1)

        def over_average(top: Callable[[int], X], item: Callable[[int], X]) -> Callable[[int], Any]:
            def run(i: int) -> Any:
                if i == 0:
                    return None
                now, before = item(i), item(i - 1)
                return given([top(i), now, before], top(i) / ((now + before) / 2), now + before)
            return run

        def of(top: str, bottom: str) -> Callable[[int], X]:
            return lambda i: share(s(top, i), s(bottom, i))

        def growth(item: str) -> Callable[[int], Any]:
            return lambda i: None if i == 0 else given([s(item, i), s(item, i - 1)], s(item, i) / s(item, i - 1) - 1, s(item, i - 1))

        def operating(i: int) -> X:
            before_tax = s("pretax_income", i)
            return when(count(s("operating_income", i)) == 1, s("operating_income", i),
                        given([before_tax], before_tax + number(s("interest_expense", i))))

        def capital(i: int) -> X:
            debt, equity = s("debt", i), s("total_equity", i)
            return given([debt, equity], debt + equity + number(s("minority_interest", i)) - number(s("cash", i)) - number(s("short_term_investments", i)))

        def other_income(i: int) -> X:
            before_tax, profit, revenue = s("pretax_income", i), here("operating_profit", i), s("revenue", i)
            return given([before_tax, profit, revenue], (before_tax - profit + number(s("interest_expense", i))) / revenue, revenue)

        def minority(i: int) -> X:
            before_tax, tax, profit = s("pretax_income", i), s("tax_provision", i), s("net_income", i)
            return given([before_tax, tax, profit], 1 - profit / (before_tax - tax), before_tax - tax)

        def net_debt_years(i: int) -> X:
            profit, worn, debt = here("operating_profit", i), s("depreciation", i), s("debt", i)
            return given([profit, worn, debt], (debt - number(s("cash", i)) - number(s("short_term_investments", i))) / (profit + worn), profit + worn)

        groups: Sequence[Tuple[str, Sequence[Tuple[str, str, str, Callable[[int], Any], str]]]] = (
            ("Growth", (
                ("revenue_growth", "Revenue growth", "pct", growth("revenue"), "Revenue / revenue of the year before - 1"),
                ("profit_growth", "Net income growth", "pct", growth("net_income"), "Only after a year with a profit"),
            )),
            ("Profit", (
                ("operating_profit", "Operating profit, USD millions", "money", operating, "Operating income; where it is not reported, profit before tax + interest"),
                ("gross_margin", "Gross margin", "pct", of("gross_profit", "revenue"), "Gross profit / revenue"),
                ("rd", "Research and development to revenue", "pct", of("rd_expense", "revenue"), "Research and development / revenue"),
                ("sga", "Selling and administration to revenue", "pct", of("sga_expense", "revenue"), "Selling, general and administrative / revenue"),
                ("margin", "Operating margin", "pct", lambda i: share(here("operating_profit", i), s("revenue", i)), "Operating profit / revenue"),
                ("net_margin", "Net margin", "pct", of("net_income", "revenue"), "Net income / revenue"),
                ("other_income", "Other income to revenue", "pct", other_income, "(Profit before tax - operating profit + interest) / revenue"),
                ("tax", "Tax rate", "pct", of("tax_provision", "pretax_income"), "Income tax / profit before tax, only in years with a profit"),
                ("minority", "Share of minority holders in profit", "pct", minority, "1 - net income / (profit before tax - tax)"),
                ("eps", "Earnings per share, on today's shares", "price", of("net_income", "diluted_shares"),
                 "Net income / diluted shares; the shares are those of the report after later splits"),
            )),
            ("Return", (
                ("roe", "Return on equity", "pct", over_average(lambda i: s("net_income", i), lambda i: s("total_equity", i)), "Net income / average equity of start and end"),
                ("roa", "Return on assets", "pct", over_average(lambda i: s("net_income", i), lambda i: s("total_assets", i)), "Net income / average assets of start and end"),
                ("capital", "Capital in the business, USD millions", "money", capital, "Borrowings + equity + minority interest - cash and short-term investments"),
                ("after_tax", "Operating profit after tax, USD millions", "money",
                 lambda i: given([here("operating_profit", i), here("tax", i)], here("operating_profit", i) * (1 - here("tax", i))), "Operating profit x (1 - tax rate)"),
                ("roic", "Return on capital", "pct", over_average(lambda i: here("after_tax", i), lambda i: here("capital", i)),
                 "Operating profit after tax / average capital of start and end"),
                ("turnover", "Revenue to assets", "x", over_average(lambda i: s("revenue", i), lambda i: s("total_assets", i)), "Revenue / average assets"),
            )),
            ("Cash", (
                ("cash_margin", "Free cash flow to revenue", "pct", of("free_cash_flow", "revenue"), "Free cash flow / revenue"),
                ("cash_profit", "Free cash flow to net income", "pct", of("free_cash_flow", "net_income"), "Only in years with a profit"),
                ("capex", "Capital expenditure to revenue", "pct", of("capital_expenditure", "revenue"), "Capital expenditure / revenue"),
                ("wear", "Depreciation to revenue", "pct", of("depreciation", "revenue"), "Depreciation and amortization / revenue"),
                ("sbc", "Stock compensation to revenue", "pct", of("stock_based_compensation", "revenue"), "Stock-based compensation / revenue"),
                ("dividends", "Dividends to net income", "pct", of("dividends_paid", "net_income"), "Only in years with a profit"),
                ("buybacks", "Repurchases to net income", "pct", of("share_repurchases", "net_income"), "Only in years with a profit"),
            )),
            ("Strength", (
                ("equity_share", "Equity to assets", "pct", of("total_equity", "total_assets"), "Shareholders' equity / total assets"),
                ("current", "Current ratio", "x", of("current_assets", "current_liabilities"), "Current assets / current liabilities"),
                ("gearing", "Borrowings to equity", "x", of("debt", "total_equity"), "Borrowings without leases / equity"),
                ("debt_years", "Net debt to operating profit before depreciation", "x", net_debt_years,
                 "(Borrowings - cash and short-term investments) / (operating profit + depreciation); below 0: more cash than debt"),
                ("cover", "Interest cover", "x", lambda i: share(here("operating_profit", i), s("interest_expense", i)), "Operating profit / interest expense"),
                ("receivable_days", "Receivables, days of revenue", "int", lambda i: given([s("receivables", i), s("revenue", i)], s("receivables", i) / s("revenue", i) * 365, s("revenue", i)),
                 "Receivables / revenue x 365"),
                ("inventory_days", "Inventory, days of cost", "int", lambda i: given([s("inventory", i), s("cost_of_revenue", i)], s("inventory", i) / s("cost_of_revenue", i) * 365, s("cost_of_revenue", i)),
                 "Inventory / cost of revenue x 365"),
            )),
        )
        row = 4
        for group, lines in groups:
            lines = [line for line in lines if not (self.data.lender and line[0] in NOT_FOR_LENDERS)]
            if not lines:
                continue
            page.text(row, 0, group, "head")
            for key, label, style, formula, how in lines:
                row += 1
                self.ratio[key] = row
                page.text(row, 0, label)
                for i in range(n):
                    page.put(row, i + 1, formula(i), style)
                page.put(row, n + 1, average(page.span(row, max(n - 2, 1), n)), style)
                page.put(row, n + 2, average(page.span(row, 1, n)), style)
                page.text(row, n + 3, how, "note")
            row += 2
        page.sheet.freeze_panes(4, 1)

    # ------------------------------------------------------------------ cash flow model
    def _cash_model(self) -> None:
        """The DCF tab with nothing changed; its inputs follow the statements where both have the same figure."""
        dcf, pages = self.data.dcf, (self.pages["DCF"], self.pages["Sensitivity"])
        self.dcf: Dict[str, X] = {}
        if dcf.get("problem") or not dcf.get("inputs"):
            for page in pages:
                self._open(page.name, "cash flow model", "", 1)
                self._empty(page, dcf.get("problem") or "no cash flow figures.")
            return
        made, inputs = dcf["parts"], dcf["inputs"]
        same_year = abs((pd.Timestamp(made["end"]) - self.data.years.columns[-1]).days) <= rf.SAME_YEAR_DAYS

        def part(label: str, dollars: float, item: str = "", style: str = "money") -> Tuple[str, float, str, Optional[str]]:
            cell = self._same(item, dollars) if item and dollars and same_year else None
            return label, dollars, style, None if cell is None else f"{cell.text}*10^6"

        cash = [cell for item in ("cash", "short_term_investments") if (cell := self.s(item)).value != NONE]
        both = same_year and len(cash) == 2 and abs(sum(c.value for c in cash) * MILLION - made["cash"]) < SAME_AMOUNT
        parts = [
            part("Free cash flow of the last year", made["free_cash_flow"], "free_cash_flow"),
            part("Interest expense", made["interest"], "interest_expense"),
            part("Tax rate", made["tax_rate"], style="pct"),
            part("Stock-based compensation", made["stock_based_compensation"], "stock_based_compensation"),
            part("Borrowings without leases", made["debt"], "debt"),
            ("Cash and short-term investments", made["cash"], "money", f"({cash[0].text}+{cash[1].text})*10^6") if both
            else part("Cash and short-term investments", made["cash"], "cash"),
        ]
        add_dcf(self.book, pages[0].sheet, pages[1].sheet, self.data.ticker, parts=parts,
                formulas={"B5": "G5+G6*(1-G7)-G8", "B11": "G9-G10"}, **inputs)
        cells = {"base": ("B5", "base_fcf"), "growth": ("B6", "growth"), "rate": ("B7", "discount_rate"), "terminal": ("B8", "terminal_growth"),
                 "fade": ("B9", "fade"), "elapsed": ("B10", "elapsed"), "net_debt": ("B11", "net_debt"), "claims": ("B12", "other_claims"),
                 "shares": ("B13", "shares")}
        for key, (cell, name) in cells.items():
            self.dcf[key] = X(f"DCF!${cell[0]}${cell[1:]}", float(inputs[name]))
        again = _project(inputs)
        self.dcf["value"] = X("DCF!$B$32", again["value_per_share"])
        self._projection = again
        self.key_figures.append(("Value per share, cash flow model", self.dcf["value"], "price", "Sheet DCF: the DCF tab of the application with nothing changed"))
        self.checks.append(("The cash flow model equals the application", rounded(self.dcf["value"] - X(repr(again["value_per_share"]), again["value_per_share"]), 4),
                            "Not 0 after you change an input: that is the effect of your change, in dollars per share"))

    def _assumption(self, key: str) -> Optional[float]:
        """A number of our own model for this company."""
        return next((a.base for a in (self.data.scenarios.assumptions if self.data.scenarios else []) if a.key == key), None)

    def _growth_start(self) -> Tuple[Any, str]:
        """Growth of revenue in the first year: the one of our model, else the average of three years."""
        own = self._assumption("revenue_growth")
        if own is not None:
            return own, "First year: as in our model. It slows down evenly to the growth after the forecast"
        low, high = GROWTH_LIMITS
        return least(most(number(self.r("revenue_growth")), low), high), f"First year: average of three years, between {low:.0%} and {high:.0%}"

    # ------------------------------------------------------------------ forecast of three statements
    def _forecast(self) -> None:
        s, r, zero = self.s, self.r, number
        horizon = int((self.data.dcf.get("inputs") or {}).get("years") or YEARS)
        page = self._open("Forecast", "three linked statements, USD millions",
                          "Every line follows from the assumptions. Change a blue or black cell of the assumptions: the years after it take the new value.", horizon + 1)
        page.sheet.set_column(horizon + 2, horizon + 2, 90)
        missing = [STATEMENTS[group][item] for group, item in (("Income statement", "revenue"), ("Balance sheet", "total_assets"), ("Balance sheet", "total_equity"))
                   if s(item).value == NONE]
        if r("margin").value == NONE:
            missing.append("Operating profit")
        if missing:
            self._empty(page, f"the last annual report has no figure for {', '.join(missing).lower()}.")
            return
        layout: Sequence[Tuple[str, Sequence[Tuple[str, str]]]] = (
            ("Assumptions", (("g", "Revenue growth"), ("margin", "Operating margin"), ("rate", "Interest rate on borrowings"), ("other", "Other income to revenue"),
                             ("tax_rate", "Tax rate"), ("minority_share", "Share of minority holders in profit"), ("wear_share", "Depreciation to revenue"),
                             ("capex_share", "Capital expenditure to revenue"), ("sbc_share", "Stock compensation to revenue"),
                             ("assets_share", "Receivables, inventory and other current assets to revenue"), ("liabilities_share", "Current liabilities without borrowings to revenue"),
                             ("dividend_share", "Dividends to net income"), ("buyback_share", "Repurchases to net income"), ("cash_share", "Least cash to revenue"))),
            ("Income statement", (("revenue", "Revenue"), ("costs", "Operating costs before depreciation"), ("wear", "Depreciation and amortization"), ("operating", "Operating profit"),
                                  ("interest", "Interest"), ("other_income", "Other income"), ("before_tax", "Profit before tax"), ("tax", "Income tax"),
                                  ("minority_profit", "Profit of minority holders"), ("net", "Net income"))),
            ("Balance sheet", (("cash", "Cash and short-term investments"), ("current", "Receivables, inventory and other current assets"), ("long", "Long-term assets"), ("assets", "Total assets"),
                               ("payables", "Current liabilities without borrowings"), ("debt", "Borrowings"), ("rest", "Other liabilities"), ("minority", "Minority interest"),
                               ("equity", "Shareholders' equity"), ("claims", "Total liabilities and equity"))),
            ("Cash flow", (("profit", "Profit with minority holders"), ("add_wear", "Depreciation and amortization"), ("add_sbc", "Stock-based compensation"), ("use_current", "Growth of current assets"),
                           ("add_payables", "Growth of current liabilities"), ("operating_cash", "Operating cash flow"), ("capex", "Capital expenditure"), ("dividends", "Dividends"),
                           ("buybacks", "Repurchases"), ("borrowed", "New borrowings"), ("change", "Change of cash"))),
            ("Against the cash flow model", (("free", "Cash flow before interest, after stock compensation"), ("model", "The same in the sheet DCF"), ("gap", "Difference"))),
        )
        at: Dict[str, int] = {}
        row = 4
        for group, lines in layout:
            page.text(row, 0, group, "head")
            for key, label in lines:
                row += 1
                at[key] = row
                page.text(row, 0, label)
            row += 2
        last = self.data.years.columns[-1]
        page.text(3, 0, "Fiscal year to", "head")
        page.text(3, 1, f"{last:%Y-%m}", "year")
        for c in range(2, horizon + 2):
            page.text(3, c, f"{last + pd.DateOffset(years=c - 1):%Y-%m}", "year")

        def cell(key: str, c: int) -> X:
            return page.at(at[key], c)

        def put(key: str, c: int, content: Any, style: str = "money") -> X:
            return page.put(at[key], c, content, style)

        # the last reported year: what the reports do not split stands in the lines "other"
        revenue = put("revenue", 1, s("revenue"))
        cash = put("cash", 1, zero(s("cash")) + zero(s("short_term_investments")))
        current = put("current", 1, when(count(s("current_assets")) == 1, zero(s("current_assets")) - cash, zero(s("receivables")) + zero(s("inventory"))))
        assets = put("assets", 1, s("total_assets"))
        put("long", 1, assets - cash - current)
        payables = put("payables", 1, when(count(s("current_liabilities")) == 1, zero(s("current_liabilities")) - zero(s("current_borrowings")), 0))
        debt, minority, equity = put("debt", 1, zero(s("debt"))), put("minority", 1, zero(s("minority_interest"))), put("equity", 1, s("total_equity"))
        rest = put("rest", 1, assets - payables - debt - minority - equity)
        put("claims", 1, payables + debt + rest + minority + equity)
        operating = put("operating", 1, self.pages["Ratios"].at(self.ratio["operating_profit"], self.n))
        reported = s("interest_expense").value != NONE and debt.value > 0
        loan_cost = to_float((self.data.dcf.get("components") or {}).get("pre_tax_cost_of_debt"), 0.05)
        rate = put("rate", 1, least(s("interest_expense") / debt, 0.15) if reported else loan_cost, "pct2")
        interest = put("interest", 1, s("interest_expense") if reported else rate * debt)
        put("wear", 1, s("depreciation"))
        put("costs", 1, given([operating], revenue - operating - zero(s("depreciation"))))
        put("before_tax", 1, s("pretax_income"))
        put("other_income", 1, given([operating, s("pretax_income")], s("pretax_income") - operating + interest))
        put("tax", 1, s("tax_provision"))
        put("net", 1, s("net_income"))
        put("minority_profit", 1, given([s("pretax_income"), s("tax_provision"), s("net_income")], s("pretax_income") - s("tax_provision") - s("net_income")))
        for key, item in (("add_wear", "depreciation"), ("add_sbc", "stock_based_compensation"), ("operating_cash", "operating_cash_flow")):
            put(key, 1, s(item))
        for key, item in (("capex", "capital_expenditure"), ("dividends", "dividends_paid"), ("buybacks", "share_repurchases")):
            put(key, 1, given([s(item)], -s(item)))

        put("g", 1, self.pages["Ratios"].at(self.ratio["revenue_growth"], self.n), "pct")
        for key, top in (("margin", "operating"), ("other", "other_income"), ("wear_share", "wear"), ("sbc_share", "add_sbc"), ("assets_share", "current"),
                         ("liabilities_share", "payables"), ("cash_share", "cash")):
            put(key, 1, share(cell(top, 1), revenue), "pct")
        for key, name in (("tax_rate", "tax"), ("minority_share", "minority"), ("capex_share", "capex"), ("dividend_share", "dividends"), ("buyback_share", "buybacks")):
            put(key, 1, self.pages["Ratios"].at(self.ratio[name], self.n), "pct")

        start, told = self._growth_start()
        goal = self._assumption("target_operating_margin")
        end = self.dcf.get("terminal")
        starts: Dict[str, Tuple[Any, str]] = {
            "g": (start, told),
            "margin": (r("margin"), "Average of the last three years") if goal is None else
                      (cell("margin", 1) + (goal - cell("margin", 1)) / horizon, f"Evenly from the last year to {goal:.0%}, the margin our model expects at the end of the forecast"),
            "rate": (rate, "Last year's interest / borrowings, 15% at most" if reported else
                     "The report gives no interest expense of its own: cost of debt of our model; the line “Other income” makes up for it"),
            "other": (zero(r("other_income")) if reported else zero(cell("other", 1)), "Average of the last three years" if reported else "As in the last year"),
            "tax_rate": (least(most(zero(r("tax")), 0), 0.35), "Average of the last three years, 35% at most"),
            "minority_share": (least(most(zero(r("minority")), 0), 0.5), "Average of the last three years"),
            "wear_share": (zero(r("wear")), "Average of the last three years"), "capex_share": (zero(r("capex")), "Average of the last three years"),
            "sbc_share": (least(zero(r("sbc")), 0.25), "Average of the last three years, 25% at most: a listing makes one year unusual"), "assets_share": (cell("assets_share", 1), "As at the end of the last year"),
            "liabilities_share": (cell("liabilities_share", 1), "As at the end of the last year"),
            "dividend_share": (least(zero(r("dividends")), 1.5), "Average of the last three years; nothing is paid in a year with a loss"),
            "buyback_share": (least(zero(r("buybacks")), 1.5), "Average of the last three years"),
            "cash_share": (least(cell("cash_share", 1), 0.05), "When cash falls below it, the company borrows the difference"),
        }
        note = horizon + 2
        for key, (first, how) in starts.items():
            page.text(at[key], note, how, "note")
            style = "pct2" if key == "rate" else "pct"
            put(key, 2, first, style)
            for c in range(3, horizon + 2):
                before = cell(key, c - 1)
                if key == "g":  # evenly from the first year to the growth after the forecast
                    target = end if end is not None else 0.025
                    before = before + (target - before) / (horizon + 2 - c)
                elif key == "margin" and goal is not None:
                    before = before + (goal - before) / (horizon + 2 - c)
                put(key, c, before, style)
        for key, how in {"long": "Before + capital expenditure - depreciation", "rest": "Unchanged", "equity": "Before + net income + stock compensation - dividends - repurchases",
                         "minority": "Before + profit of minority holders", "interest": "On the borrowings at the start of the year", "cash": "Before + change of cash",
                         "borrowed": "Only to keep the least cash", "model": "Grows by the growth of cash flow of the DCF sheet, not by the lines above",
                         "gap": "Large: the cash flow model and the statements tell different stories. Look which one you believe"}.items():
            page.text(at[key], note, how, "note")

        for c in range(2, horizon + 2):
            p = c - 1
            revenue = put("revenue", c, cell("revenue", p) * (1 + cell("g", c)))
            operating = put("operating", c, revenue * cell("margin", c))
            wear = put("wear", c, revenue * cell("wear_share", c))
            put("costs", c, revenue - operating - wear)
            interest = put("interest", c, cell("debt", p) * cell("rate", c))
            other = put("other_income", c, revenue * cell("other", c))
            before_tax = put("before_tax", c, operating - interest + other)
            tax = put("tax", c, most(before_tax, 0) * cell("tax_rate", c))
            minority_profit = put("minority_profit", c, most(before_tax - tax, 0) * cell("minority_share", c))
            net = put("net", c, before_tax - tax - minority_profit)
            current = put("current", c, revenue * cell("assets_share", c))
            payables = put("payables", c, revenue * cell("liabilities_share", c))
            profit = put("profit", c, net + minority_profit)
            put("add_wear", c, wear)
            sbc = put("add_sbc", c, revenue * cell("sbc_share", c))
            use, add = put("use_current", c, cell("current", p) - current), put("add_payables", c, payables - cell("payables", p))
            operating_cash = put("operating_cash", c, profit + cell("add_wear", c) + sbc + use + add)
            capex = put("capex", c, -(revenue * cell("capex_share", c)))
            dividends = put("dividends", c, -(most(net, 0) * cell("dividend_share", c)))
            buybacks = put("buybacks", c, -(most(net, 0) * cell("buyback_share", c)))
            inside = operating_cash + capex + dividends + buybacks
            borrowed = put("borrowed", c, most(revenue * cell("cash_share", c) - (cell("cash", p) + inside), 0))
            change = put("change", c, inside + borrowed)
            cash = put("cash", c, cell("cash", p) + change)
            long = put("long", c, cell("long", p) - capex - wear)
            put("assets", c, cash + current + long)
            debt, rest = put("debt", c, cell("debt", p) + borrowed), put("rest", c, cell("rest", p))
            minority = put("minority", c, cell("minority", p) + minority_profit)
            equity = put("equity", c, cell("equity", p) + net + sbc + dividends + buybacks)
            put("claims", c, payables + debt + rest + minority + equity)
            free = put("free", c, operating_cash + capex + interest * (1 - cell("tax_rate", c)) - sbc)
            if self.dcf:
                letter = xl_col_to_name(c - 1)
                model = put("model", c, X(f"DCF!{letter}19", self._projection["forecast_fcf"][c - 2]) / MILLION)
                put("gap", c, free - model)
            else:
                put("model", c, None)
                put("gap", c, None)
        page.sheet.freeze_panes(4, 1)
        years = range(2, horizon + 2)
        self._balance_checks(page, at, horizon)
        self.checks.append(("Long-term assets stay above zero", total(*(when(cell("long", c) < 0, 1, 0) for c in years)),
                            "Years in which depreciation has eaten more than the company owns. Not 0: raise capital expenditure or lower depreciation"))
        self.checks.append(("Years in which the company must borrow", total(*(when(cell("borrowed", c) > 0, 1, 0) for c in years)),
                            "For information: the payouts and spending of the assumptions exceed the cash of these years"))

    def _balance_checks(self, page: Page, at: Mapping[str, int], horizon: int) -> None:
        """Assets less claims of every year, on the sheet Checks."""
        self.balance = [(c, rounded(page.at(at["assets"], c) - page.at(at["claims"], c), 3)) for c in range(1, horizon + 2)]

    # ------------------------------------------------------------------ banks and insurers
    def _excess_block(self, page: Page, row: int, v: Mapping[str, X], years: int) -> Tuple[X, Dict[str, int]]:
        """Excess returns year by year from ``row`` on; returns the value of the equity and the rows."""
        labels = {"year": "Year", "roe": "Return on equity", "payout": "Share of profit paid out", "opening": "Equity at the start", "income": "Net income",
                  "excess": "Profit above the cost of equity", "present": "Present value", "closing": "Equity at the end"}
        at = {key: row + n for n, key in enumerate(labels)}
        for key, label in labels.items():
            page.text(at[key], 0, label)
        for c in range(1, years + 1):
            year = page.put(at["year"], c, c, "int", entry=False)
            step = (year - 1) / max(years - 1, 1)
            roe = page.put(at["roe"], c, v["roe"] + (v["sustainable"] - v["roe"]) * step, "pct")
            payout = page.put(at["payout"], c, v["payout"] + (v["stable"] - v["payout"]) * step, "pct")
            opening = page.put(at["opening"], c, v["book"] if c == 1 else page.at(at["closing"], c - 1), "dollars")
            income = page.put(at["income"], c, roe * opening, "dollars")
            excess = page.put(at["excess"], c, (roe - v["cost"]) * opening, "dollars")
            page.put(at["present"], c, excess * (1 + v["cost"]) ** -year, "dollars")
            page.put(at["closing"], c, opening + income * (1 - payout), "dollars")
        row = at["closing"] + 1
        page.text(row, 0, "Present value of the years after")
        later = page.put(row, 1, when(v["cost"] > v["growth"], (v["sustainable"] - v["cost"]) * page.at(at["closing"], years) / (v["cost"] - v["growth"])
                                      * (1 + v["cost"]) ** -years, NONE), "dollars")
        page.text(row + 1, 0, "Value of the equity")
        value = page.put(row + 1, 1, given([later], v["book"] + total(page.span(at["present"], 1, years)) + later), "dollars")
        return value, at

    def _equity_model(self) -> None:
        used, page = self.data.excess, self.pages["Equity"]
        self.equity: Dict[str, X] = {}
        value = to_float(used.get("value_per_share"))
        years = int(used.get("forecast_years") or YEARS)
        self._open("Equity", "excess return model, dollars",
                   "Value = equity of today + what the company earns above the cost of equity. Blue cells are inputs.", max(years, 5), width=17)
        if value is None:
            self._empty(page, str(used.get("error") or "the excess return method gives no value for this company."))
            return
        book, same = float(used["book_value"]), None
        equity, preferred = self.s("total_equity"), number(self.s("preferred_stock"))
        if equity.value != NONE and abs((equity.value - preferred.value) * MILLION - book) < SAME_AMOUNT:
            same = (equity - preferred) * 10 ** 6
        entries = (("book", "Common equity, last report", same if same is not None else book, "dollars"),
                   ("roe", "Return on equity now", min(max(float(used["return_on_equity"]), -0.5), 0.5), "pct2"),
                   ("sustainable", "Return on equity in the long run", float(used["sustainable_roe"]), "pct2"),
                   ("payout", "Share of profit paid out now", min(max(float(used["payout_ratio"]), 0.0), 1.0), "pct2"),
                   ("cost", "Cost of equity", float(used["cost_of_equity"]), "pct2"), ("growth", "Growth after the forecast", float(used["terminal_growth"]), "pct2"),
                   ("shares", "Shares outstanding", float(used["equity_value"]) / value, "dollars"), ("price", "Share price", self.data.price, "price"))
        page.text(3, 0, "Inputs", "head")
        for row, (key, label, content, style) in enumerate(entries, start=4):
            page.text(row, 0, label)
            page.put(row, 1, content, style)
            self.equity[key] = page.at(row, 1, fixed=True)
        row = 4 + len(entries)
        page.text(row, 0, "Share of profit paid out in the long run")
        page.put(row, 1, self._stable_payout(self.equity), "pct2")
        self.equity["stable"] = page.at(row, 1, fixed=True)
        page.text(row, 2, "What growth leaves over: 1 - growth / return on equity", "note")
        page.text(row + 2, 0, "Forecast", "head")
        worth, self._equity_rows = self._excess_block(page, row + 3, self.equity, years)
        row += 14
        self._equity_years = years
        page.text(row, 0, "Value per share", "strong")
        per_share = page.put(row, 1, given([worth], worth / self.equity["shares"]), "price")
        self.equity["value"] = page.at(row, 1, fixed=True)
        page.text(row + 1, 0, "Difference to the share price")
        page.put(row + 1, 1, given([self.equity["price"], per_share], per_share / self.equity["price"] - 1, self.equity["price"]), "pct")
        page.text(row + 2, 0, "Price to equity the value means")
        page.put(row + 2, 1, given([worth], worth / self.equity["book"]), "x")
        self.key_figures.append(("Value per share, excess return model", self.equity["value"], "price", "Sheet Equity: one method of our fair value"))
        self.checks.append(("The excess return model equals the application", rounded(self.equity["value"] - value, 4),
                            "Not 0 after you change an input: that is the effect of your change, in dollars per share"))

    @staticmethod
    def _stable_payout(v: Mapping[str, X]) -> X:
        return when(v["sustainable"] > v["growth"], least(most(1 - v["growth"] / v["sustainable"], 0), 1), 1)

    def _lender_forecast(self) -> None:
        """Profit, balance and movement of funds of a bank or an insurer in short form."""
        years = getattr(self, "_equity_years", YEARS)
        page = self._open("Forecast", "short forecast of a bank or insurer, USD millions",
                          "Loans, deposits and reserves are the business itself, so there is no operating profit, working capital or capital expenditure to forecast.", years + 1)
        page.sheet.set_column(years + 2, years + 2, 80)
        if not self.equity or self.s("total_assets").value == NONE:
            self._empty(page, "the excess return model or the total assets are missing.")
            return
        model, rows = self.pages["Equity"], self._equity_rows
        lines = (("Assumptions", (("leverage", "Assets to common equity"),)),
                 ("Income", (("net", "Net income"), ("paid", "Dividends and repurchases"), ("kept", "Profit kept"))),
                 ("Balance sheet", (("assets", "Total assets"), ("others", "Deposits, reserves, borrowings, preferred stock"), ("equity", "Common equity"), ("claims", "Total liabilities and equity"))),
                 ("Movement of funds", (("placed", "New loans, securities and cash"), ("own", "Paid from profit kept"), ("taken", "Paid from new deposits and borrowings"))))
        at: Dict[str, int] = {}
        row = 4
        for group, items in lines:
            page.text(row, 0, group, "head")
            for key, label in items:
                row += 1
                at[key] = row
                page.text(row, 0, label)
            row += 2
        last = self.data.years.columns[-1]
        page.text(3, 0, "Fiscal year to", "head")
        assets, equity = page.put(at["assets"], 1, self.s("total_assets")), page.put(at["equity"], 1, self.equity["book"] / MILLION)
        others = page.put(at["others"], 1, assets - equity)
        page.put(at["claims"], 1, others + equity)
        page.put(at["net"], 1, self.s("net_income"))
        page.put(at["leverage"], 1, assets / equity, "x")
        for c in range(1, years + 2):
            page.text(3, c, f"{last + pd.DateOffset(years=c - 1):%Y-%m}", "year")
            if c == 1:
                continue
            p = c - 1
            leverage = page.put(at["leverage"], c, page.at(at["leverage"], p), "x")
            net = page.put(at["net"], c, model.at(rows["income"], p) / MILLION)
            paid = page.put(at["paid"], c, -(net * model.at(rows["payout"], p)))
            kept = page.put(at["kept"], c, net + paid)
            equity = page.put(at["equity"], c, page.at(at["equity"], p) + kept)
            placed = page.put(at["placed"], c, equity * leverage - page.at(at["assets"], p))
            page.put(at["own"], c, kept)
            taken = page.put(at["taken"], c, placed - kept)
            page.put(at["assets"], c, page.at(at["assets"], p) + placed)
            others = page.put(at["others"], c, page.at(at["others"], p) + taken)
            page.put(at["claims"], c, others + equity)
        for key, how in (("leverage", "As at the end of the last year"), ("net", "From the sheet Equity"), ("taken", "What the profit kept does not cover; below 0: funds are given back")):
            page.text(at[key], years + 2, how, "note")
        page.sheet.freeze_panes(4, 1)
        self._balance_checks(page, at, years)

    # ------------------------------------------------------------------ similar companies
    def _peers(self) -> None:
        cards = self.data.peers
        page = self._open("Peers", "companies with similar figures, USD millions",
                          "The closest companies of the sector by the metrics of our rating, last fiscal year. Blue figures come from filings with SEC and Yahoo Finance; "
                          "multiples are formulas. Only companies that are listed today.", 20, first=38)
        if len(cards) < 2:
            self._empty(page, "the company is not in the rated universe, or the universe was not downloaded (Market Screener).")
            return
        raw = (("price", "Price", "price", 1.0), ("market_cap", "Market value", "money", MILLION), ("shares", "Shares, millions", "money", MILLION),
               ("revenue_0", "Revenue", "money", MILLION), ("revenue_3", "Revenue three years before", "money", MILLION), ("operating_income_0", "Operating income", "money", MILLION),
               ("net_income_0", "Net income", "money", MILLION), ("equity_0", "Equity", "money", MILLION), ("debt_0", "Borrowings", "money", MILLION),
               ("cash_0", "Cash", "money", MILLION), ("short_term_investments_0", "Short-term investments", "money", MILLION),
               ("operating_cash_flow_0", "Operating cash flow", "money", MILLION), ("capex_0", "Capital expenditure", "money", MILLION))
        page.text(3, 0, "Figures", "head")
        page.text(3, 1, "Year to", "year")
        for c, (_, label, _, _) in enumerate(raw, start=2):
            page.sheet.write_string(3, c, label, self.formats["tall"])
        cells: List[Dict[str, X]] = []
        for n, (symbol, card) in enumerate(cards.iterrows(), start=4):
            page.text(n, 0, f"{card['name']} ({symbol})", "strong" if n == 4 else "text")
            page.text(n, 1, str(card.get("fiscal_year_end") or "-")[:7])
            found = {}
            for c, (key, _, style, unit) in enumerate(raw, start=2):
                value = to_float(card.get(key))
                found[key] = page.put(n, c, None if value is None else (abs(value) if key == "capex_0" else value) / unit, style)
            cells.append(found)
        top, size = 6 + len(cards), len(cards)

        def worth(v: Mapping[str, X]) -> X:
            return v["market_cap"] + v["debt_0"] - number(v["cash_0"]) - number(v["short_term_investments_0"])

        ratios: Sequence[Tuple[str, str, Callable[[Mapping[str, X]], X]]] = (
            ("P/E", "x", lambda v: share(v["market_cap"], v["net_income_0"])), ("Price to sales", "x", lambda v: share(v["market_cap"], v["revenue_0"])),
            ("Price to equity", "x", lambda v: share(v["market_cap"], v["equity_0"])),
            ("Business value to operating income", "x", lambda v: given([v["market_cap"], v["debt_0"], v["operating_income_0"]], worth(v) / v["operating_income_0"], v["operating_income_0"])),
            ("Free cash flow yield", "pct", lambda v: given([v["operating_cash_flow_0"], v["capex_0"], v["market_cap"]],
                                                            (v["operating_cash_flow_0"] - v["capex_0"]) / v["market_cap"], v["market_cap"])),
            ("Operating margin", "pct", lambda v: share(v["operating_income_0"], v["revenue_0"])), ("Net margin", "pct", lambda v: share(v["net_income_0"], v["revenue_0"])),
            ("Return on equity, year end", "pct", lambda v: share(v["net_income_0"], v["equity_0"])),
            ("Growth a year, 3 years", "pct", lambda v: given([v["revenue_0"], v["revenue_3"]], (most(v["revenue_0"], 0) / v["revenue_3"]) ** (1 / 3) - 1, v["revenue_3"])),
        )
        page.text(top, 0, "Multiples and returns", "head")
        middle, own = top + size + 1, top + 1
        page.text(middle, 0, "Middle of the similar companies", "strong")
        page.text(middle + 1, 0, f"{self.data.ticker} against the middle")
        for c, (label, style, formula) in enumerate(ratios, start=2):
            page.sheet.write_string(top, c, label, self.formats["tall"])
            for n, v in enumerate(cells):
                page.text(own + n, 0, f"{cards.iloc[n]['name']} ({cards.index[n]})", "strong" if n == 0 else "text")
                page.put(own + n, c, formula(v), style)
            between = page.put(middle, c, median(page.span(own + 1, c, c, own + size - 1)), style)
            mine = page.at(own, c)
            page.put(middle + 1, c, given([mine, between], mine - between) if style == "pct" else given([mine, between], mine / between - 1, between), "pct")
        page.sheet.set_row(3, 45)
        page.sheet.set_row(top, 45)
        page.sheet.set_column(2, 20, 13)
        row, v = middle + 4, cells[0]
        page.text(row, 0, f"{self.data.ticker} at the middle multiple, dollars per share", "head")
        found = []
        for label, c, earns in (("At the middle P/E", 2, "net_income_0"), ("At the middle price to sales", 3, "revenue_0"), ("At the middle price to equity", 4, "equity_0"),
                                ("At the middle business value to operating income", 5, "operating_income_0")):
            row += 1
            page.text(row, 0, label)
            between = page.at(middle, c)
            amount = between * v[earns]
            needed = [between, v[earns], v["shares"]]
            if earns == "operating_income_0":
                amount, needed = amount - v["debt_0"] + number(v["cash_0"]) + number(v["short_term_investments_0"]), [*needed, v["debt_0"]]
            found.append(page.put(row, 2, given(needed, amount / v["shares"], v[earns]), "price"))
        page.text(row + 1, 0, "Middle of these", "strong")
        page.put(row + 1, 2, median(page.span(row - 3, 2, 2, row)), "price")
        page.text(row + 2, 0, "A multiple of other companies shows what the market pays for them, not what this company is worth. It is not part of our fair value.", "note")
        page.sheet.freeze_panes(0, 1)

    # ------------------------------------------------------------------ scenarios
    def _scenarios(self) -> None:
        found = self.data.scenarios
        page = self._open("Scenarios", "bear, base and bull case",
                          "The base case is our model with nothing changed; the other two start from the lower and upper quarter of the company's own years. "
                          "These are not forecasts and have no probabilities.", max(YEARS, self._horizon()), width=15)
        if found is None or found.problem or not found.assumptions:
            self._empty(page, (found.problem if found else "") or "no cases for this company.")
            return
        for c, text in enumerate(("Assumption", *sc.CASES, "Least in its past", "Middle", "Most")):
            page.text(3, c, text, "year" if c else "head")
        cells: Dict[str, Dict[str, X]] = {case: {} for case in sc.CASES}
        link = {"sustainable_roe": "sustainable", "terminal_growth": "growth", "payout_ratio": "payout", "cost_of_equity": "cost"} if self.data.lender and self.equity else {}
        row = 3
        for line in found.assumptions:
            row += 1
            page.text(row, 0, line.name)
            for c, case in enumerate(sc.CASES, start=1):
                own = self.equity[link[line.key]] if case == sc.BASE and line.key in link else line.start(case)
                cells[case][line.key] = page.put(row, c, own, "pct2")
            for c, key in enumerate(("low", "middle", "high"), start=4):
                page.put(row, c, getattr(line.past, key) if line.past else None, "pct2", entry=False)
        row += 1
        page.text(row, 0, "Value per share in the application", "strong")
        for c, case in enumerate(sc.CASES, start=1):
            page.put(row, c, found.value(found.start(case)), "price", entry=False)
        page.text(row, 4, "Fixed numbers: our model for this kind of company, which has more steps than this file", "note")
        row += 1
        page.text(row, 0, "Value per share in this file", "strong")
        live = row
        if link:
            row = self._lender_cases(page, row + 3, cells, live)
            page.text(live, 4, "Formulas below: the model of the sheet Equity with the assumptions of each case", "note")
        elif self.dcf and {"revenue_growth", "discount_rate", "terminal_growth"} <= set(cells[sc.BASE]):
            row = self._cash_cases(page, row + 3, cells, live)
            page.text(live, 4, "Formulas below: the model of the sheet DCF moved by the distance of each case from the base", "note")
        else:
            for c in (1, 2, 3):
                page.put(live, c, None, "price")
            page.text(live, 4, "The sheet DCF has no value for this company" if not self.dcf else "The method of this company has no counterpart in this file", "note")
        for c, case in enumerate(sc.CASES, start=1):
            self.key_figures.append((f"{case} case, per share", page.at(live, c), "price", "Sheet Scenarios, calculated in this file"))

    def _horizon(self) -> int:
        return int((self.data.dcf.get("inputs") or {}).get("years") or YEARS)

    def _lender_cases(self, page: Page, row: int, cells: Mapping[str, Mapping[str, X]], live: int) -> int:
        for c, case in enumerate(sc.CASES, start=1):
            own = cells[case]
            v = {**self.equity, "sustainable": own["sustainable_roe"], "growth": own["terminal_growth"], "payout": own["payout_ratio"], "cost": own["cost_of_equity"]}
            page.text(row, 0, f"{case} case", "head")
            page.text(row + 1, 0, "Share of profit paid out in the long run")
            v["stable"] = page.put(row + 1, 1, self._stable_payout(v), "pct2")
            worth, _ = self._excess_block(page, row + 2, {k: _fixed(x) for k, x in v.items()}, self._equity_years)
            page.put(live, c, given([worth], most(worth / self.equity["shares"], 0)), "price")
            row += 14
        self.checks.append(("The base case equals the sheet Equity", rounded(page.at(live, 2) - self.equity["value"], 4), "Both use the same model"))
        return row

    def _cash_cases(self, page: Page, row: int, cells: Mapping[str, Mapping[str, X]], live: int) -> int:
        years, d = self._horizon(), self.dcf
        page.text(row, 0, "Tax rate")
        page.put(row, 1, self.data.tax_rate, "pct2")
        tax = page.at(row, 1, fixed=True)
        row += 2
        timing = {key: [X(f"DCF!{xl_col_to_name(c)}{line}", value) for c, value in enumerate(values, start=1)]
                  for key, line, values in (("share", 20, self._projection["shares_of_year"]), ("time", 21, self._projection["times"]))}
        for c, case in enumerate(sc.CASES, start=1):
            own, base = {k: _fixed(x) for k, x in cells[case].items()}, {k: _fixed(x) for k, x in cells[sc.BASE].items()}
            page.text(row, 0, f"{case} case", "head")
            labels = ("Growth in the first year", "Discount rate", "Growth after the forecast", "Starting cash flow", "Growth", "Cash flow", "Present value", "Present value of the years after")
            for n, label in enumerate(labels, start=1):
                page.text(row + n, 0, label)
            growth = page.put(row + 1, 1, d["growth"] + own["revenue_growth"] - base["revenue_growth"], "pct2")
            rate = page.put(row + 2, 1, d["rate"] + own["discount_rate"] - base["discount_rate"], "pct2")
            later = page.put(row + 3, 1, d["terminal"] + own["terminal_growth"] - base["terminal_growth"], "pct2")
            start = d["base"]
            revenue = self.s("revenue")
            for key in (k for k in own if k not in ("revenue_growth", "discount_rate", "terminal_growth")):
                change = (own[key] - base[key]) * number(revenue) * 10 ** 6
                start = start - change if key == "capex" else start + change * (1 - tax)
            start = page.put(row + 4, 1, start, "dollars")
            growth, rate, later = (_fixed(x) for x in (growth, rate, later))
            flow = start
            for n in range(1, years + 1):
                step = page.put(row + 5, n, when(d["fade"] == 1, growth + (later - growth) * (n - 1) / max(years - 1, 1), growth), "pct")
                flow = page.put(row + 6, n, (start if n == 1 else flow) * (1 + step), "dollars")
                page.put(row + 7, n, flow * timing["share"][n - 1] * (1 + rate) ** -timing["time"][n - 1], "dollars")
            after = page.put(row + 8, 1, when(rate > later, flow * (1 + later) / (rate - later) * (1 + rate) ** -(years - 0.5 - d["elapsed"]), NONE), "dollars")
            worth = total(page.span(row + 7, 1, years)) + after - d["net_debt"] - d["claims"]
            page.put(live, c, given([after], most(worth / d["shares"], 0)), "price")
            row += 11
        self.checks.append(("The base case equals the sheet DCF", rounded(page.at(live, 2) - d["value"], 4), "Both use the same model"))
        return row

    # ------------------------------------------------------------------ checks and contents
    def _checks(self) -> None:
        balance: List[Tuple[int, X]] = getattr(self, "balance", [])
        page = self._open("Checks", "does the file hold together", "0 everywhere: fine.", max(len(balance), 3), first=52)
        row = 3
        page.text(row, 0, "Forecast: total assets - liabilities - equity", "head")
        last = self.data.years.columns[-1]
        parts = []
        if balance:
            for c, (n, difference) in enumerate(balance, start=1):
                page.text(row, c, f"{last + pd.DateOffset(years=n - 1):%Y-%m}", "year")
                page.put(row + 1, c, difference, "price")
            page.text(row + 1, 0, "USD millions")
            page.text(row + 2, 0, "The three statements are linked: a mistake in any line of the forecast shows here.", "note")
            parts = [page.span(row + 1, 1, len(balance))]
        else:
            page.text(row + 1, 0, f"{NONE}: there is no forecast for this company.")
        row = 7
        page.text(row, 0, "Other checks", "head")
        for label, formula, note in self.checks:
            row += 1
            page.text(row, 0, label)
            page.put(row, 1, formula, "int" if "Years" in label or "stay" in label else "price")
            page.text(row, 2, note, "note")
        row += 2
        page.text(row, 0, "The forecast balances in every year", "strong")
        answer = when(most(*parts) - least(*parts) == 0, "Yes", "No") if parts else None
        self.verdict = page.put(row, 1, answer, "answer")

    def _contents(self) -> None:
        data, page = self.data, self.pages["Contents"]
        page.sheet.set_column(0, 0, 44)
        page.sheet.set_column(1, 1, 16)
        page.sheet.set_column(2, 2, 100)
        page.sheet.set_landscape()
        page.sheet.set_paper(9)
        page.sheet.fit_to_pages(1, 1)
        page.text(0, 0, f"{data.name} ({data.ticker})", "title")
        page.text(1, 0, f"Made on {date.today():%Y-%m-%d}. Sector: {data.sector}. Last fiscal year to {data.years.columns[-1]:%Y-%m-%d}.", "note")
        row = 3
        page.text(row, 0, "Key figures", "head")
        figures = [("Share price", data.price, "price", "On the day the file was made"),
                   ("Our fair value", data.fair_value, "price", "All methods of our model for this kind of company with their weights. A fixed number: this file has only a part of them"),
                   *self.key_figures, ("The forecast balances in every year", self.verdict, "answer", "Sheet Checks")]
        for label, value, style, note in figures:
            row += 1
            page.text(row, 0, label)
            page.put(row, 1, value, style, entry=False)
            page.text(row, 2, note, "note")
        row += 2
        page.text(row, 0, "Sheets", "head")
        about = {"Statements": "Ten years of reported figures with links to the reports", "Ratios": "Growth, profit, return, cash and strength, each a formula on the statements",
                 "Forecast": "Income statement, balance sheet and cash flow of the coming years; begin with its assumptions",
                 "DCF": "Cash flow model: starting cash flow, growth, discount rate, value per share", "Sensitivity": "The same value at other discount rates and growth",
                 "Equity": "Excess return model for banks and insurers", "Peers": "Companies with similar figures and their multiples",
                 "Scenarios": "Bear, base and bull case", "Checks": "Whether the forecast balances and the models equal the application"}
        for name in self.pages:
            if name != "Contents":
                row += 1
                page.sheet.write_url(row, 0, f"internal:{name}!A1", self.formats["link"], name)
                page.text(row, 2, about[name])
        row += 2
        page.text(row, 0, "How to use it", "head")
        page.sheet.write_number(row + 1, 0, 123, self.formats["dollars_entry"])
        page.text(row + 1, 2, "Blue on yellow: an input. Change it and everything that depends on it recalculates. There are no macros.")
        page.sheet.write_number(row + 2, 0, 123, self.formats["dollars"])
        page.text(row + 2, 2, "Black: a formula. In the forecast you can overwrite the cell of one year; later years follow it.")
        page.text(row + 3, 0, NONE)
        page.text(row + 3, 2, "The sources do not have the figure. A ratio never takes it as zero; in the forecast the amount stands in the lines “other”.")
        page.sheet.merge_range(row + 5, 0, row + 6, 2, dossier.DISCLAIMER, self.formats["wrap"])
        page.sheet.set_row(row + 5, 30)
        page.sheet.activate()


def _fixed(x: X) -> X:
    """The same cell with $ signs."""
    if not x.cell or "$" in x.text:
        return x
    sheet, cell = x.text.split("!")
    letters = cell.rstrip("0123456789")
    return X(f"{sheet}!${letters}${cell[len(letters):]}", x.value, cell=True)


def _project(inputs: Mapping[str, Any]) -> Dict[str, Any]:
    """The projection of the DCF tab with the timing of its cash flows."""
    found = dcf_projection(inputs["base_fcf"], inputs["growth"], inputs["discount_rate"], inputs["terminal_growth"], inputs["years"],
                           inputs["net_debt"] + inputs["other_claims"], inputs["shares"], fade=inputs["fade"], elapsed=inputs["elapsed"])
    timing = flow_timing(inputs["years"], inputs["elapsed"])
    return {**found, "shares_of_year": [s for s, _ in timing], "times": [t for _, t in timing]}
