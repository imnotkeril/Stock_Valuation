"""
Excel formulas that know their own result.

An expression holds the text of the formula and the value Excel will get, so a workbook shows its figures even in a
viewer that does not calculate. Missing figures are the text :data:`NONE`; arithmetic with text or a division by zero
gives an error, as in Excel, and :meth:`Page.put` refuses to write it.
"""

from __future__ import annotations

import operator
import statistics
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from xlsxwriter.utility import xl_rowcol_to_cell

NONE = "No data"
ERROR = object()
#: Binding strength of operators in Excel
_ATOM, _POWER, _SIGN, _TIMES, _PLUS, _COMPARE = 9, 8, 7, 6, 5, 4


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class X:
    """Text of a formula, its value, and how strongly its outermost operator binds."""

    __slots__ = ("text", "value", "level", "cell")
    __hash__ = None  # type: ignore[assignment]  # == builds a formula

    def __init__(self, text: str, value: Any, level: int = _ATOM, cell: bool = False):
        self.text, self.value, self.level, self.cell = text, value, level, cell

    def _in(self, level: int) -> str:
        return self.text if self.level >= level else f"({self.text})"

    def _with(self, other: Any, sign: str, run: Callable[[Any, Any], Any], level: int, turned: bool = False) -> "X":
        left, right = (const(other), self) if turned else (self, const(other))
        try:
            value = run(left.value, right.value) if is_number(left.value) and is_number(right.value) else ERROR
        except (ZeroDivisionError, OverflowError):
            value = ERROR
        if isinstance(value, complex):
            value = ERROR
        return X(f"{left._in(level)}{sign}{right._in(level + 1)}", value, level)

    def __add__(self, other: Any) -> "X":
        return self._with(other, "+", operator.add, _PLUS)

    def __radd__(self, other: Any) -> "X":
        return self._with(other, "+", operator.add, _PLUS, True)

    def __sub__(self, other: Any) -> "X":
        return self._with(other, "-", operator.sub, _PLUS)

    def __rsub__(self, other: Any) -> "X":
        return self._with(other, "-", operator.sub, _PLUS, True)

    def __mul__(self, other: Any) -> "X":
        return self._with(other, "*", operator.mul, _TIMES)

    def __rmul__(self, other: Any) -> "X":
        return self._with(other, "*", operator.mul, _TIMES, True)

    def __truediv__(self, other: Any) -> "X":
        return self._with(other, "/", operator.truediv, _TIMES)

    def __rtruediv__(self, other: Any) -> "X":
        return self._with(other, "/", operator.truediv, _TIMES, True)

    def __pow__(self, other: Any) -> "X":
        return self._with(other, "^", operator.pow, _POWER)

    def __neg__(self) -> "X":
        return X(f"-{self._in(_ATOM)}", -self.value if is_number(self.value) else ERROR, _SIGN)

    def __gt__(self, other: Any) -> "X":
        return self._with(other, ">", operator.gt, _COMPARE)

    def __ge__(self, other: Any) -> "X":
        return self._with(other, ">=", operator.ge, _COMPARE)

    def __lt__(self, other: Any) -> "X":
        return self._with(other, "<", operator.lt, _COMPARE)

    def __eq__(self, other: Any) -> "X":  # type: ignore[override]
        return self._with(other, "=", operator.eq, _COMPARE)


def const(value: Any) -> X:
    if isinstance(value, X):
        return value
    if is_number(value):
        return X(repr(value), value, _ATOM if value >= 0 else _SIGN)
    return X(f'"{value}"', value)


def _numbers(args: Sequence[X]) -> List[float]:
    """Numbers among the arguments. Text inside cells is passed over, as Excel does."""
    out: List[float] = []
    for arg in args:
        out += [v for v in (arg.value if isinstance(arg.value, list) else [arg.value]) if is_number(v)]
    return out


def _call(name: str, args: Sequence[Any], run: Callable[[List[float]], Any]) -> X:
    found = [const(a) for a in args]
    try:
        value = ERROR if any(a.value is ERROR for a in found) else run(_numbers(found))
    except (ValueError, ZeroDivisionError, statistics.StatisticsError):
        value = ERROR
    return X(f"{name}({','.join(a.text for a in found)})", value)


def count(*args: Any) -> X:
    return _call("COUNT", args, len)


def total(*args: Any) -> X:
    return _call("SUM", args, sum)


def most(*args: Any) -> X:
    return _call("MAX", args, lambda v: max(v, default=0))


def least(*args: Any) -> X:
    return _call("MIN", args, lambda v: min(v, default=0))


def rounded(x: Any, digits: int) -> X:
    return X(f"ROUND({const(x).text},{digits})", round(x.value, digits) + 0.0 if is_number(x.value) else ERROR)


def number(x: X) -> X:
    """The figure, 0 for a cell with text."""
    return X(f"N({x.text})", x.value if is_number(x.value) else ERROR if x.value is ERROR else 0)


def when(test: X, yes: Any, no: Any) -> X:
    yes, no = const(yes), const(no)
    value = ERROR if test.value is ERROR else yes.value if test.value else no.value
    return X(f"IF({test.text},{yes.text},{no.text})", value)


def given(cells: Sequence[X], result: Any, positive: Optional[X] = None) -> X:
    """``result`` when every cell holds a number (and ``positive`` is above 0), else "No data"."""
    inner = result if positive is None else when(positive > 0, result, NONE)
    return when(count(*cells) == len(cells), inner, NONE)


def share(top: X, bottom: X) -> X:
    return given([top, bottom], top / bottom, bottom)


def average(cells: X) -> X:
    return when(count(cells) > 0, _call("AVERAGE", [cells], statistics.fmean), NONE)


def median(cells: X) -> X:
    return when(count(cells) > 0, _call("MEDIAN", [cells], statistics.median), NONE)


class Page:
    """One sheet. Every cell that is written can be used in the formulas that follow."""

    def __init__(self, book: Any, name: str, formats: Dict[str, Any]):
        self.name, self.sheet, self._formats = name, book.add_worksheet(name), formats
        self._values: Dict[Tuple[int, int], Any] = {}

    def put(self, row: int, column: int, content: Any, style: str = "money", entry: bool = True) -> X:
        """A number is an input, an :class:`X` a formula, None a missing figure; other text is written as it is."""
        formats = self._formats
        if isinstance(content, X):
            if content.value is ERROR or isinstance(content.value, list):
                raise ValueError(f"{self.name}!{xl_rowcol_to_cell(row, column)} gives an error: {content.text}")
            text = content.text.replace(f"{self.name}!", "")
            self.sheet.write_formula(row, column, f"={text}", formats[style], content.value)
            value = content.value
        elif is_number(content):
            self.sheet.write_number(row, column, content, formats[f"{style}_entry" if entry else style])
            value = content
        else:
            value = NONE if content is None else str(content)
            self.sheet.write_string(row, column, value, formats[style])
        self._values[row, column] = value
        return self.at(row, column)

    def at(self, row: int, column: int, fixed: bool = False) -> X:
        return X(f"{self.name}!{xl_rowcol_to_cell(row, column, fixed, fixed)}", self._values[row, column], cell=True)

    def span(self, row: int, first: int, last: int, last_row: Optional[int] = None) -> X:
        bottom = row if last_row is None else last_row
        return X(f"{self.name}!{xl_rowcol_to_cell(row, first)}:{xl_rowcol_to_cell(bottom, last)}",
                 [self._values.get((r, c)) for r in range(row, bottom + 1) for c in range(first, last + 1)])

    def text(self, row: int, column: int, text: str, style: str = "text") -> None:
        self.sheet.write_string(row, column, text, self._formats[style])
