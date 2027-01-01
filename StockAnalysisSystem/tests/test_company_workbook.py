"""Workbook of a company (SPEC AC71.1, AC71.2): every formula is calculated here on its own, without the values stored in the file."""

import io
import re
import statistics
import zipfile

import pandas as pd
import pytest
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter, range_boundaries
from streamlit.testing.v1 import AppTest

from StockAnalysisSystem.src.models import scenarios as sc
from StockAnalysisSystem.src.pages import company_workbook as cw
from StockAnalysisSystem.src.utils import report_library
from StockAnalysisSystem.src.utils.sheet_math import ERROR, NONE, X, given, number, share, when
from StockAnalysisSystem.tests.app_driver import open_company
from StockAnalysisSystem.tests.test_dossier import rated  # noqa: F401 - fixture
from StockAnalysisSystem.tests.test_market_screener import snapshot  # noqa: F401 - fixture

TOKEN = re.compile(r'"[^"]*"|(?:(\w+)!)?(\$?[A-Z]{1,2}\$?\d+)(?::(\$?[A-Z]{1,2}\$?\d+))?')


def _numbers(args):
    flat = [v for a in args for v in (a if isinstance(a, list) else [a])]
    return [v for v in flat if isinstance(v, (int, float)) and not isinstance(v, bool)]


FUNCTIONS = {
    "COUNT": lambda *a: len(_numbers(a)), "SUM": lambda *a: sum(_numbers(a)), "MAX": lambda *a: max(_numbers(a), default=0),
    "MIN": lambda *a: min(_numbers(a), default=0), "AVERAGE": lambda *a: statistics.fmean(_numbers(a)),
    "MEDIAN": lambda *a: statistics.median(_numbers(a)), "ROUND": lambda v, d: round(v, d), "N": lambda v: v if isinstance(v, (int, float)) else 0,
}


class Calculator:
    """A small Excel: IF reads only the branch it takes, text in arithmetic is an error."""

    def __init__(self, data):
        self.book, self._known = load_workbook(io.BytesIO(data)), {}

    def set(self, sheet, ref, value):
        self.book[sheet][ref] = value
        self._known = {}

    def value(self, sheet, ref):
        key = sheet, ref
        if key not in self._known:
            raw = self.book[sheet][ref].value
            self._known[key] = self._run(sheet, raw[1:]) if isinstance(raw, str) and raw.startswith("=") else raw
        return self._known[key]

    def _run(self, sheet, formula):
        def swap(match):
            if match.group(0).startswith('"'):
                return match.group(0)
            where, start, end = match.group(1) or sheet, match.group(2).replace("$", ""), match.group(3)
            return f"_range('{where}','{start}:{end.replace('$', '')}')" if end else f"_cell('{where}','{start}')"

        code = _branches(TOKEN.sub(swap, formula))
        code = re.sub(r"(?<![<>=])=(?!=)", "==", code.replace("^", "**"))

        def cells(where, area):
            c1, r1, c2, r2 = range_boundaries(area)
            return [self.value(where, f"{get_column_letter(c)}{r}") for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]
        return eval(code, {"__builtins__": {}}, {**FUNCTIONS, "_cell": self.value, "_range": cells})

    def formulas(self, sheets=None):
        for sheet in sheets or self.book.sheetnames:
            for row in self.book[sheet].iter_rows():
                for cell in row:
                    if isinstance(cell.value, str) and cell.value.startswith("="):
                        yield sheet, cell.coordinate

    def row(self, sheet, label):
        """Values of the first row with this label."""
        rows = self.book[sheet]
        found = next(r for r in range(1, rows.max_row + 1) if str(rows.cell(r, 1).value).startswith(label))
        return found, [self.value(sheet, rows.cell(found, c).coordinate) for c in range(2, rows.max_column + 1)]


def _branches(code):
    """IF(a,b,c) as a Python expression that evaluates one branch."""
    found = re.search(r"\bIF\(", code)
    if not found:
        return code
    parts, depth, quoted, start = [], 0, False, found.end()
    for i in range(found.end(), len(code)):
        sign = code[i]
        quoted = quoted != (sign == '"')
        if quoted:
            continue
        if sign in ",)" and depth == 0:
            parts.append(code[start:i])
            start = i + 1
            if sign == ")":
                break
        depth += (sign == "(") - (sign == ")")
    test, yes, no = (_branches(p) for p in parts)
    return f"{code[:found.start()]}(({yes}) if ({test}) else ({no})){_branches(code[start:])}"


@pytest.fixture
def data(rated):  # noqa: F811
    return cw.load("AAPL")


def balance(live):
    return [v for v in live.row("Checks", "USD millions")[1] if v is not None]


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ticker", ["AAPL", "JPM", "XOM"])
def test_every_formula_gives_the_stored_value_and_the_forecast_balances(rated, ticker):  # noqa: F811
    file = cw.build(cw.load(ticker))
    live, stored = Calculator(file), load_workbook(io.BytesIO(file), data_only=True)
    sheets = [s for s in live.book.sheetnames if s != "Sensitivity"]  # its SUMPRODUCT is calculated in test_dcf_workbook
    checked = 0
    for sheet, ref in live.formulas(sheets):
        want, got = stored[sheet][ref].value, live.value(sheet, ref)
        assert got == (want if isinstance(want, str) else pytest.approx(want, rel=1e-9, abs=1e-9)), f"{sheet}!{ref}"
        checked += 1
    assert checked > 400
    years = balance(live)
    assert len(years) >= 4 and years == [0] * len(years)
    assert live.row("Checks", "The forecast balances in every year")[1][0] == "Yes"
    assert not any(str(cell.value).startswith("#") for sheet in stored for row in sheet.iter_rows() for cell in row)


def test_sheets_and_no_macros(data):
    file = cw.build(data)
    names = ["Contents", "Statements", "Ratios", "Forecast", "DCF", "Sensitivity", "Peers", "Scenarios", "Checks"]
    book = load_workbook(io.BytesIO(file))
    assert book.sheetnames == names
    assert not any("vba" in name.lower() for name in zipfile.ZipFile(io.BytesIO(file)).namelist())
    links = [cell.hyperlink.location for row in book["Contents"].iter_rows() for cell in row if cell.hyperlink]
    assert links == [f"{name}!A1" for name in names[1:]]
    text = " ".join(str(cell.value) for row in book["Contents"].iter_rows() for cell in row)
    assert "Not investment advice" in text and "recalculates" in text
    for sheet in ("Ratios", "Checks"):  # figures of these sheets are formulas only
        assert not [c.coordinate for row in book[sheet].iter_rows() for c in row if isinstance(c.value, (int, float))]


# ---------------------------------------------------------------------------
# The same figures as in the application
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ticker", ["AAPL", "XOM"])
def test_the_cash_flow_model_equals_the_tab(ticker):
    live = Calculator(cw.build(cw.load(ticker)))
    at = open_company(ticker, "Valuation", "Models", "DCF")
    shown = {m.label: m.value for m in at.metric}
    assert f"${live.value('DCF', 'B32'):,.2f}" == shown["Value per share"]
    assert live.row("Checks", "The cash flow model equals the application")[1][0] == 0


def test_the_excess_return_model_and_its_cases_equal_the_application():
    data = cw.load("JPM")
    live = Calculator(cw.build(data))
    assert "DCF" not in live.book.sheetnames
    assert live.row("Equity", "Value per share")[1][0] == pytest.approx(data.excess["value_per_share"])
    assert live.row("Scenarios", "Value per share in this file")[1][:3] == pytest.approx(
        [data.scenarios.value(data.scenarios.start(case)) for case in sc.CASES])
    ratios = [row[0].value for row in live.book["Ratios"].iter_rows()]
    assert "Return on equity" in ratios and "Operating margin" not in ratios and "Current ratio" not in ratios


def test_ten_years_of_statements_and_ratios(data):
    live = Calculator(cw.build(data))
    last = data.years.columns[-1]
    revenue, profit, equity = (data.years.loc[item] for item in ("revenue", "net_income", "total_equity"))
    assert live.row("Statements", "Revenue")[1][: len(revenue)] == pytest.approx(list(revenue / 1e6))
    place = len(data.years.columns) - 1
    assert live.row("Ratios", "Net margin")[1][place] == pytest.approx(profit[last] / revenue[last])
    assert live.row("Ratios", "Return on equity")[1][place] == pytest.approx(profit[last] / equity.iloc[-2:].mean())
    growth = revenue.pct_change().iloc[-3:].mean()
    assert live.row("Ratios", "Revenue growth")[1][place + 1] == pytest.approx(growth)


# ---------------------------------------------------------------------------
# A changed cell
# ---------------------------------------------------------------------------
def test_a_changed_assumption_moves_the_statements_and_they_still_balance(data):
    live = Calculator(cw.build(data))
    row, before = live.row("Forecast", "Operating margin")
    _, profit = live.row("Forecast", "Net income")
    live.set("Forecast", f"D{row}", before[2] / 2)  # the second forecast year
    _, after = live.row("Forecast", "Net income")
    assert after[1] == pytest.approx(profit[1]) and after[2] < profit[2] * 0.7 and after[3] < profit[3] * 0.7
    for label, value in (("Repurchases to net income", 1.4), ("Capital expenditure to revenue", 0.3), ("Revenue growth", -0.5)):
        live.set("Forecast", f"C{live.row('Forecast', label)[0]}", value)
    assert max(v for v in live.row("Forecast", "New borrowings")[1] if isinstance(v, (int, float))) > 0  # the company borrows instead of negative cash
    assert min(v for v in live.row("Forecast", "Cash and short-term")[1] if isinstance(v, (int, float))) > 0
    assert set(balance(live)) == {0}


def test_a_reported_figure_reaches_the_value(data):
    live = Calculator(cw.build(data))
    row, flow = live.row("Statements", "Operating cash flow")
    column = get_column_letter(len(data.years.columns) + 1)
    before = live.value("DCF", "B32")
    live.set("Statements", f"{column}{row}", flow[len(data.years.columns) - 1] * 1.2)
    assert live.value("DCF", "B32") > before * 1.1
    assert live.row("Scenarios", "Value per share in this file")[1][1] == pytest.approx(live.value("DCF", "B32"))
    assert live.row("Checks", "The cash flow model equals the application")[1][0] > 0


def test_a_case_moves_by_its_own_cells(data):
    live = Calculator(cw.build(data))
    row, _ = live.row("Scenarios", "Cost of capital")
    _, before = live.row("Scenarios", "Value per share in this file")
    live.set("Scenarios", f"B{row}", 0.2)
    _, after = live.row("Scenarios", "Value per share in this file")
    assert after[0] < before[0] and after[1:3] == pytest.approx(before[1:3])


# ---------------------------------------------------------------------------
# Gaps
# ---------------------------------------------------------------------------
def test_gaps_are_no_data_and_never_zero(data):
    data.years.loc["inventory"] = float("nan")
    data.years.iloc[data.years.index.get_loc("net_income"), -1] = -5e9
    data.peers = pd.DataFrame()
    data.scenarios = sc.Scenarios(problem="No method gives a value.")
    data.dcf = {**data.dcf, "problem": "The cash flow is negative."}
    live = Calculator(cw.build(data))
    n = len(data.years.columns)
    assert live.row("Statements", "Inventory")[1][:n] == [NONE] * n and set(live.row("Ratios", "Inventory, days")[1][: n + 2]) == {NONE}
    assert live.row("Ratios", "Dividends to net income")[1][n - 1] == NONE  # a loss
    for sheet, why in (("Peers", "not in the rated universe"), ("Scenarios", "No method gives a value."), ("DCF", "The cash flow is negative.")):
        assert str(live.book[sheet]["A4"].value).startswith(NONE) and why in live.book[sheet]["A4"].value
    for sheet, ref in live.formulas():
        live.value(sheet, ref)  # no error anywhere
    assert set(balance(live)) == {0}


def test_without_assets_there_is_no_forecast(data):
    data.years.loc["total_assets"] = float("nan")
    live = Calculator(cw.build(data))
    assert "total assets" in live.book["Forecast"]["A4"].value
    assert live.row("Checks", "The forecast balances in every year")[1][0] == NONE


def test_similar_companies_are_formulas(data):
    live = Calculator(cw.build(data))
    sheet, cards = live.book["Peers"], data.peers
    first = 6 + len(cards) + 2
    assert sheet[f"C{first}"].value.startswith("=") and len(cards) == 6
    multiples = (cards["market_cap"] / cards["net_income_0"].where(cards["net_income_0"] > 0)).dropna()
    assert live.value("Peers", f"C{first}") == pytest.approx(multiples.iloc[0])
    assert live.row("Peers", "Middle of the similar companies")[1][1] == pytest.approx(multiples.iloc[1:].median())


def test_formulas_know_their_errors():
    text, zero, five = X("A!B1", NONE), X("A!B2", 0.0), X("A!B3", 5.0)
    assert (five + text).value is ERROR and (five / zero).value is ERROR
    assert share(five, zero).value == NONE and share(five, text).value == NONE and number(text).value == 0
    assert when(five > 1, five, five / zero).value == 5 and given([text], five).value == NONE
    assert (five - (five - 2)).text == "A!B3-(A!B3-2)" and (five ** -five).text == "A!B3^(-A!B3)" and (2 * (five + 1)).text == "2*(A!B3+1)"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def _page():
    from StockAnalysisSystem.src.pages.reports import run_reports_page

    run_reports_page()


def test_the_reports_page_writes_the_workbook(rated):  # noqa: F811
    at = AppTest.from_function(_page, default_timeout=60).run()
    at.radio(key="reports_type").set_value("Workbook").run()
    at.button(key="reports_workbook_generate").click().run()
    assert not at.exception and [s.value for s in at.success] == ["Workbook ready: AAPL"]
    at.button(key="reports_workbook_save").click().run()
    saved = report_library.saved_reports()
    assert [(s.report_type, list(s.files)) for s in saved] == [("Workbook", ["excel"])]
    assert load_workbook(io.BytesIO(saved[0].read("excel"))).sheetnames[0] == "Contents"
    at.text_input(key="reports_workbook_ticker").set_value("ZZZZ").run()
    at.button(key="reports_workbook_generate").click().run()
    assert at.warning and not at.exception
