"""
Excel workbook of the DCF tab with live formulas (SPEC F45).

The workbook repeats ``page_helpers.dcf_projection`` cell by cell, so a changed input recalculates the
value in Excel. Every formula also stores the value the app computed, for viewers that do not recalculate.
The company workbook (``pages/company_workbook.py``) contains the same two sheets.
"""

from __future__ import annotations

from datetime import date
from io import BytesIO
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import xlsxwriter
from xlsxwriter.utility import xl_col_to_name

from StockAnalysisSystem.src.pages.company_analysis.page_helpers import dcf_projection
from StockAnalysisSystem.src.valuation.timing import flow_timing

DISCOUNT_STEPS = (-0.02, -0.01, 0.0, 0.01, 0.02)
TERMINAL_STEPS = (-0.01, -0.005, 0.0, 0.005, 0.01)
DISCLAIMER = "Research and educational tool, not investment advice."
NOT_AVAILABLE = "n/a"
#: Label, value, style and formula of an extra input; without a formula the value is an input
Part = Tuple[str, float, str, Optional[str]]


def dcf_workbook(ticker: str, **inputs: Any) -> bytes:
    """Workbook bytes; the inputs are those of :func:`add_dcf`."""
    buffer = BytesIO()
    book = xlsxwriter.Workbook(buffer, {"in_memory": True})
    add_dcf(book, book.add_worksheet("DCF"), book.add_worksheet("Sensitivity"), ticker, **inputs)
    book.close()
    return buffer.getvalue()


def add_dcf(book: Any, sheet: Any, grid: Any, ticker: str, *, base_fcf: float, growth: float, discount_rate: float,
            terminal_growth: float, years: int, fade: bool, elapsed: float, net_debt: float, other_claims: float,
            shares: float, price: Optional[float], parts: Sequence[Part] = (),
            formulas: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """
    Fill the sheets "DCF" and "Sensitivity" and return the projection of the app.

    Args:
        other_claims: Minority interest + preferred stock - non-operating investments.
        parts: Figures the inputs are made of, written from D5 (labels) and G5 (values) down.
        formulas: Cell of an input (B5 to B14) -> formula that gives its value from ``parts``.
    """
    claims = net_debt + other_claims

    def project(rate: float, terminal: float) -> Optional[Dict[str, Any]]:
        return dcf_projection(base_fcf, growth, rate, terminal, years, claims, shares, fade=fade, elapsed=elapsed)

    dcf = project(discount_rate, terminal_growth)
    if dcf is None:
        raise ValueError("The DCF inputs do not give a value.")
    for page in (sheet, grid):
        page.set_landscape()
        page.set_paper(9)
        page.fit_to_pages(1, 1)
    title = book.add_format({"bold": True, "font_size": 14})
    bold = book.add_format({"bold": True, "bottom": 1})
    note = book.add_format({"italic": True, "font_color": "#666666"})
    styles = {"money": "#,##0", "pct": "0.00%", "price": "#,##0.00", "number": "0.000", "int": "0"}
    calc = {key: book.add_format({"num_format": code}) for key, code in styles.items()}
    entry = {key: book.add_format({"num_format": code, "font_color": "#0000FF", "bg_color": "#FFF9E5"})
             for key, code in styles.items()}

    # ------------------------------------------------------------------ DCF sheet
    sheet.set_column(0, 0, 46)
    sheet.set_column(1, max(years, 5), 16)
    sheet.write("A1", f"{ticker}: discounted cash flow", title)
    sheet.write("A2", f"As of {date.today():%Y-%m-%d}. Blue cells are inputs: change them and the value recalculates. "
                      f"{DISCLAIMER}", note)
    sheet.write("A4", "Inputs", bold)
    inputs = [
        ("Starting unlevered free cash flow", base_fcf, "money"),
        ("Growth, first forecast year", growth, "pct"),
        ("Discount rate (WACC)", discount_rate, "pct"),
        ("Terminal growth", terminal_growth, "pct"),
        ("Fade growth to terminal growth (1 = yes, 0 = no)", int(fade), "int"),
        ("Part of the first forecast year already passed", elapsed, "number"),
        ("Net debt", net_debt, "money"),
        ("Minority interest + preferred stock - investments", other_claims, "money"),
        ("Shares outstanding", shares, "money"),
        ("Share price", price, "price"),
    ]
    for row, (label, value, style) in enumerate(inputs, start=4):  # B5 to B14
        sheet.write(row, 0, label)
        if value is None:
            sheet.write_blank(row, 1, None, entry[style])
        elif formula := (formulas or {}).get(f"B{row + 1}"):
            sheet.write_formula(row, 1, f"={formula}", calc[style], value)
        else:
            sheet.write_number(row, 1, value, entry[style])

    if parts:
        sheet.write("D4", "Where the inputs come from", bold)
    for row, (label, value, style, formula) in enumerate(parts, start=4):
        sheet.write(row, 3, label)
        if formula:
            sheet.write_formula(row, 6, f"={formula}", calc[style], value)
        else:
            sheet.write_number(row, 6, value, entry[style])

    last = xl_col_to_name(years)
    sheet.write("A16", "Forecast", bold)
    for row, label in enumerate(("Year", "Growth", "Unlevered free cash flow", "Share of the year still to come",
                                 "Years from today", "Discount factor", "Present value"), start=16):
        sheet.write(row, 0, label)
    for i, (share, time) in enumerate(flow_timing(years, elapsed)):
        col, previous = xl_col_to_name(i + 1), "$B$5" if i == 0 else f"{xl_col_to_name(i)}19"
        sheet.write_number(16, i + 1, i + 1, calc["int"])
        for row, formula, value, style in (
            (18, f"=IF($B$9=1,$B$6+($B$8-$B$6)*({col}17-1)/({years}-1),$B$6)", dcf["growth_rates"][i], "pct"),
            (19, f"={previous}*(1+{col}18)", dcf["forecast_fcf"][i], "money"),
            (20, "=1-$B$10" if i == 0 else "=1", share, "number"),
            (21, "=(1-$B$10)/2" if i == 0 else f"={col}17-0.5-$B$10", time, "number"),
            (22, f"=(1+$B$7)^-{col}21", (1 + discount_rate) ** -time, "number"),
            (23, f"={col}19*{col}20*{col}22", dcf["present_values"][i], "money"),
        ):
            sheet.write_formula(f"{col}{row}", formula, calc[style], value)

    sheet.write("A25", "Value", bold)
    value = dcf["value_per_share"]
    results = [
        ("Present value of the forecast", f"=SUM(B23:{last}23)", dcf["pv_fcf"], "money"),
        ("Terminal value", f"={last}19*(1+$B$8)/($B$7-$B$8)", dcf["terminal_value"], "money"),
        ("Present value of the terminal value", f"=B27*(1+$B$7)^-({years}-0.5-$B$10)", dcf["pv_terminal"], "money"),
        ("Enterprise value", "=B26+B28", dcf["enterprise_value"], "money"),
        ("Less net debt and other claims", "=-(B11+B12)", -claims, "money"),
        ("Equity value", "=B29+B30", dcf["equity_value"], "money"),
        ("Value per share", "=B31/B13", value, "price"),
        ("Difference to the share price", f'=IF(B14>0,B32/B14-1,"{NOT_AVAILABLE}")',
         value / price - 1 if price else NOT_AVAILABLE, "pct"),
        ("Terminal value share of enterprise value", "=B28/B29", dcf["pv_terminal"] / dcf["enterprise_value"], "pct"),
    ]
    for row, (label, formula, cached, style) in enumerate(results, start=25):  # B26 to B34
        sheet.write(row, 0, label)
        sheet.write_formula(row, 1, formula, calc[style], cached)
    sheet.write("A36", "The discount rate must stay above terminal growth. The number of forecast years is fixed in "
                       "this file: change it in the app and download again.", note)

    # ------------------------------------------------------------------ sensitivity sheet
    grid.set_column(0, 0, 30)
    grid.set_column(1, max(years, 5), 16)
    grid.write("A1", "Value per share: discount rate (across) and terminal growth (down)", title)
    grid.write("A2", "Follows the inputs on the DCF sheet.", note)
    grid.write("A4", "Terminal growth / discount rate", bold)
    grid.write("A11", "Free cash flow for each terminal growth", bold)
    for i, step in enumerate(DISCOUNT_STEPS, start=1):
        grid.write_formula(3, i, f"=DCF!$B$7+({step})", calc["pct"], discount_rate + step)
    for i in range(1, years + 1):
        grid.write_number(10, i, i, calc["int"])
    for i, step in enumerate(TERMINAL_STEPS):
        row, path_row, terminal = 5 + i, 12 + i, max(terminal_growth + step, 0.0)
        path = project(max(discount_rate, terminal + 0.01), terminal)["forecast_fcf"]
        grid.write_formula(f"A{row}", f"=MAX(DCF!$B$8+({step}),0)", calc["pct"], terminal)
        grid.write_formula(f"A{path_row}", f"=A{row}", calc["pct"], terminal)
        for year in range(1, years + 1):
            col = xl_col_to_name(year)
            previous = "DCF!$B$5" if year == 1 else f"{xl_col_to_name(year - 1)}{path_row}"
            grid.write_formula(
                f"{col}{path_row}",
                f"={previous}*(1+IF(DCF!$B$9=1,DCF!$B$6+($A{path_row}-DCF!$B$6)*({col}$11-1)/({years}-1),DCF!$B$6))",
                calc["money"], path[year - 1])
        for i_rate, rate_step in enumerate(DISCOUNT_STEPS, start=1):
            col = xl_col_to_name(i_rate)
            rate = discount_rate + rate_step
            point = project(rate, terminal) if rate > terminal else None
            grid.write_formula(
                f"{col}{row}",
                f"=IF({col}$4>$A{row},(SUMPRODUCT($B{path_row}:${last}{path_row},DCF!$B$20:${last}$20,"
                f"(1+{col}$4)^-DCF!$B$21:${last}$21)+${last}{path_row}*(1+$A{row})/({col}$4-$A{row})"
                f'*(1+{col}$4)^-({years}-0.5-DCF!$B$10)-DCF!$B$11-DCF!$B$12)/DCF!$B$13,"{NOT_AVAILABLE}")',
                calc["price"], point["value_per_share"] if point else NOT_AVAILABLE)
    return dcf
