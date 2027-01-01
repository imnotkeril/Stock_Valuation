"""Excel DCF (SPEC F45): the formulas, evaluated on their own, give the app's value after an input change."""

import re
from io import BytesIO

import numpy as np
import pytest
from openpyxl import load_workbook
from openpyxl.utils import range_boundaries

from StockAnalysisSystem.src.pages.company_analysis.dcf_workbook import dcf_workbook
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import dcf_projection

INPUTS = dict(base_fcf=5e9, growth=0.09, discount_rate=0.085, terminal_growth=0.025, years=7, fade=True, elapsed=0.4,
              net_debt=8e9, other_claims=-1e9, shares=4e8, price=210.0)
TOKEN = re.compile(r'"[^"]*"|(?:(\w+)!)?(\$?[A-Z]+\$?\d+)(?::(\$?[A-Z]+\$?\d+))?')


class Sheet:
    """Evaluates the few Excel functions the workbook uses."""

    def __init__(self, data):
        self.book = load_workbook(BytesIO(data))

    def value(self, sheet, ref):
        raw = self.book[sheet][ref].value
        return self.evaluate(sheet, raw[1:]) if isinstance(raw, str) and raw.startswith("=") else raw

    def evaluate(self, sheet, formula):
        refs = {}

        def swap(match):
            if match.group(0).startswith('"'):
                return match.group(0)
            where, start, end = match.group(1) or sheet, match.group(2).replace("$", ""), match.group(3)
            if end:
                c1, r1, c2, r2 = range_boundaries(f"{start}:{end.replace('$', '')}")
                cells = [self.book[where].cell(r, c).coordinate for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]
                refs[f"v{len(refs)}"] = np.array([self.value(where, c) for c in cells], dtype=float)
            else:
                refs[f"v{len(refs)}"] = self.value(where, start)
            return f"v{len(refs) - 1}"

        code = TOKEN.sub(swap, formula).replace("^", "**")
        code = re.sub(r"(?<![<>=])=(?!=)", "==", code)
        # Only the branch taken is evaluated in Excel; here both are, and the grid never has rate == growth
        functions = {"IF": lambda test, yes, no: yes if test else no, "SUM": np.sum, "MAX": max,
                     "SUMPRODUCT": lambda *a: float(np.sum(np.prod(a, axis=0)))}
        return eval(code, {"__builtins__": {}}, {**functions, **refs})


def app_value(**changes):
    given = {**INPUTS, **changes}
    return dcf_projection(given["base_fcf"], given["growth"], given["discount_rate"], given["terminal_growth"],
                          given["years"], given["net_debt"] + given["other_claims"], given["shares"],
                          fade=given["fade"], elapsed=given["elapsed"])["value_per_share"]


def test_formulas_and_stored_values_match_the_app():
    data = dcf_workbook("TEST", **INPUTS)
    stored = load_workbook(BytesIO(data), data_only=True)
    live = Sheet(data)
    checked = 0
    for sheet in ("DCF", "Sensitivity"):
        for row in live.book[sheet].iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    assert live.value(sheet, cell.coordinate) == pytest.approx(stored[sheet][cell.coordinate].value), \
                        f"{sheet}!{cell.coordinate}"
                    checked += 1
    assert checked > 100
    assert live.value("DCF", "B32") == pytest.approx(app_value())
    assert live.value("Sensitivity", "D7") == pytest.approx(app_value())  # the middle of the grid


@pytest.mark.parametrize("cell, change", [
    ("B5", {"base_fcf": 6e9}), ("B6", {"growth": 0.02}), ("B7", {"discount_rate": 0.1}),
    ("B8", {"terminal_growth": 0.03}), ("B9", {"fade": False}), ("B10", {"elapsed": 0.0}),
    ("B11", {"net_debt": 0.0}), ("B12", {"other_claims": 3e9}), ("B13", {"shares": 5e8})])
def test_a_changed_input_recalculates_like_the_app(cell, change):
    live = Sheet(dcf_workbook("TEST", **INPUTS))
    live.book["DCF"][cell] = float(next(iter(change.values())))
    assert live.value("DCF", "B32") == pytest.approx(app_value(**change))
    assert live.value("Sensitivity", "D7") == pytest.approx(app_value(**change))


def test_missing_price_and_discount_below_terminal_growth_read_as_not_available():
    data = dcf_workbook("TEST", **{**INPUTS, "price": None, "discount_rate": 0.04, "terminal_growth": 0.025})
    stored = load_workbook(BytesIO(data), data_only=True)
    assert stored["DCF"]["B33"].value == "n/a"
    assert stored["Sensitivity"]["B9"].value == "n/a"  # 2 % discount rate, 3.5 % growth
