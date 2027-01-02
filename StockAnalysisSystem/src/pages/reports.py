"""
Reports page.

Entry point: :func:`run_reports_page` (no arguments).

Arranges the documents of :mod:`.dossier` and :mod:`.report_templates` and the company and valuation reports of
:class:`~StockAnalysisSystem.src.utils.export.ReportGenerator` and offers
them for download as Excel, CSV, JSON, PDF, PowerPoint and HTML. Generated reports
(including the rendered files) are kept in ``st.session_state`` per report
type, so they persist while other widgets change.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Mapping, Optional

import pandas as pd
import streamlit as st

from StockAnalysisSystem.src.config import normalize_sector
from StockAnalysisSystem.src.industry import sector_metrics as sm
from StockAnalysisSystem.src.industry.universe import UNIVERSE, lookup_company
from StockAnalysisSystem.src.models import report_review
from StockAnalysisSystem.src.models.scenarios import CASES, weighted
from StockAnalysisSystem.src.navigation import get_active_ticker
from StockAnalysisSystem.src.pages import (
    company_workbook,
    dossier,
    report_builder,
    report_templates,
)
from StockAnalysisSystem.src.pages.company_analysis.page_helpers import plain_text
from StockAnalysisSystem.src.pages.comparison.peer_passports import MAX_COMPANIES
from StockAnalysisSystem.src.utils import journal, report_layout, report_library
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.export import (
    EXPORT_FORMATS,
    Report,
    ReportGenerator,
    ReportSection,
    available_formats,
)
from StockAnalysisSystem.src.utils.financial_data import build_financial_data, is_empty, to_float

logger = logging.getLogger(__name__)

RESULTS_KEY = "reports_results"
DEFAULT_TICKER = "AAPL"

#: Report type -> description
REPORT_TYPES: Dict[str, str] = {
    "Dossier": "Everything the application knows about one company in ten chapters (about 20 pages): the main page, business, industry, "
               "ten years of finances, management, valuation, opinions, risks, what would break the idea, sources.",
    "Passport": "One company on two pages: value, what the price needs, who thinks what, rating, styles, red flags and reports.",
    "Note": "What one report of a company changed, on two to four pages: results, unusual changes, promises, red flags, our value, the price and brokers.",
    "Comparison": f"Two to {MAX_COMPANIES} companies side by side on four to eight pages: value, rating, red flags, opinions, metrics of the sector, ten years.",
    "Sector": "One sector on six to twelve pages: how it earns, its metrics, leaders and laggards, the largest companies, its fund, what usually goes wrong.",
    "Workbook": "One company in Excel with live formulas and no macros: ten years of statements, ratios, a forecast of three linked statements, "
                "the cash flow model, similar companies and three scenarios. Change a cell and everything recalculates.",
    "Company": "Overview, key metrics, price performance, financial statements, ratios, risk and valuation "
               "for one company.",
    "Valuation": "Sector-specific valuation with every method, assumptions, method details and the DCF "
                 "cash-flow forecast.",
}

FORMAT_ORDER = ["pdf", "pptx", "excel", "csv", "json", "html"]
_TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.\-^=]{0,14}$")


class _NoData(Exception):
    """Raised inside cached loaders so empty results are not cached."""


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _get_data_loader() -> DataLoader:
    return DataLoader()


@st.cache_data(ttl=900, show_spinner=False)
def _cached_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    prices = _get_data_loader().get_historical_prices(ticker, start, end)
    if prices is None or prices.empty:
        raise _NoData(ticker)
    return prices


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_statement(ticker: str, statement_type: str) -> pd.DataFrame:
    frame = _get_data_loader().get_financial_statements(ticker, statement_type, "annual")
    if frame is None or frame.empty:
        raise _NoData(ticker)
    return frame


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_info(ticker: str) -> Dict[str, Any]:
    info = _get_data_loader().get_company_info(ticker)
    if not info:
        raise _NoData(ticker)
    return dict(info)


def _guarded(loader: Callable[..., Any], empty: Any, *args: Any) -> Any:
    try:
        return loader(*args)
    except _NoData:
        return empty
    except Exception:
        logger.exception("Data loading failed: %s%s", getattr(loader, "__name__", loader), args)
        return empty


def load_prices(ticker: str, years: float = 1.0) -> pd.DataFrame:
    end = datetime.now()
    start = end - timedelta(days=int(365.25 * years))
    return _guarded(_cached_prices, pd.DataFrame(), ticker, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))


def load_company(ticker: str, years: float = 1.0) -> Dict[str, Any]:
    """``{"ticker", "company_info", "price_data", "financial_data"}`` (pieces may be empty)."""
    info = _guarded(_cached_info, {}, ticker)
    prices = load_prices(ticker, years)
    statements = {key: _guarded(_cached_statement, pd.DataFrame(), ticker, stype)
                  for key, stype in (("income_statement", "income"), ("balance_sheet", "balance"),
                                     ("cash_flow", "cash"))}
    if not info:
        record = lookup_company(ticker)
        if record:
            info = {"symbol": record["symbol"], "name": record["name"], "sector": record["sector"],
                    "industry": record["subsector"]}
    return {"ticker": ticker, "company_info": info, "price_data": prices,
            "financial_data": build_financial_data(company_info=info, price_data=prices, **statements)}


def has_data(bundle: Mapping[str, Any]) -> bool:
    financial = bundle.get("financial_data") or {}
    return not (is_empty(bundle.get("price_data")) and all(
        is_empty(financial.get(k)) for k in ("income_statement", "balance_sheet", "cash_flow")))


# ---------------------------------------------------------------------------
# Analysis helpers (all defensive: failures are logged and skipped)
# ---------------------------------------------------------------------------
def run_valuation(bundle: Mapping[str, Any], **overrides: Any) -> Optional[Dict[str, Any]]:
    try:
        from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory

        result = ValuationFactory(_get_data_loader()).get_company_valuation(
            bundle["ticker"], financial_data=bundle["financial_data"], **overrides)
        return dict(result) if isinstance(result, Mapping) else None
    except Exception:
        logger.exception("Valuation failed for %s", bundle.get("ticker"))
        return None


def run_sensitivity(bundle: Mapping[str, Any], valuation: Mapping[str, Any],
                    overrides: Optional[Mapping[str, Any]] = None) -> Optional[pd.DataFrame]:
    """Tornado table around ``valuation`` (made with the same ``overrides``)."""
    try:
        from StockAnalysisSystem.src.models.sensitivity import analyse
        from StockAnalysisSystem.src.valuation.sector_factor import ValuationFactory

        value = to_float(valuation.get("value_per_share"))
        if not value or value <= 0:
            return None
        factory = ValuationFactory(_get_data_loader())
        info = bundle.get("company_info") or {}
        model = factory.get_valuation_model(normalize_sector(info.get("sector")), info.get("industry"))

        def value_of(change: Dict[str, Any]) -> Optional[float]:
            result = factory.get_company_valuation(bundle["ticker"], financial_data=bundle["financial_data"],
                                                   **{**dict(overrides or {}), **change})
            return to_float((result or {}).get("value_per_share"))

        return analyse(value_of, model.get_parameters(valuation.get("subsector")),
                       valuation.get("assumptions") or {}, value, to_float(valuation.get("current_price")))
    except Exception:
        logger.exception("Sensitivity analysis failed for %s", bundle.get("ticker"))
        return None


def run_ratios(bundle: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        from StockAnalysisSystem.src.models.ratio_analysis import FinancialRatioAnalyzer

        ratios = FinancialRatioAnalyzer().calculate_ratios(bundle["financial_data"])
        return dict(ratios) if isinstance(ratios, Mapping) else None
    except Exception:
        logger.exception("Ratio analysis failed for %s", bundle.get("ticker"))
        return None


def run_risk(bundle: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        from StockAnalysisSystem.src.models.bankruptcy_models import BankruptcyAnalyzer

        sector = (bundle.get("company_info") or {}).get("sector")
        risk = BankruptcyAnalyzer().get_comprehensive_risk_assessment(bundle["financial_data"], sector)
        return dict(risk) if isinstance(risk, Mapping) and not risk.get("error") else None
    except Exception:
        logger.exception("Risk analysis failed for %s", bundle.get("ticker"))
        return None


# ---------------------------------------------------------------------------
# Report builders (data loading + ReportGenerator)
# ---------------------------------------------------------------------------
def scenario_section(saved: journal.SavedScenarios) -> ReportSection:
    """The user's own bear, base and bull case as a section of a report."""
    table = pd.DataFrame([[r["name"], *r["values"], *(r["past"] or [None] * 3)] for r in saved.rows],
                         columns=["Assumption", *CASES, "Least in its past", "Middle", "Most"])
    metrics: Dict[str, Any] = {f"{case}, per share": value for case, value in zip(CASES, saved.values)}
    if saved.chances:
        metrics["Weighted by own probabilities"] = weighted(saved.values, saved.chances)
    metrics["Price that day"] = saved.price
    return ReportSection(
        "Own Scenarios", metrics=metrics, metric_formats=dict.fromkeys(metrics, "price"), table=table,
        table_formats={"Assumption": "text", "*": "pct"},
        text=[f"Assumptions chosen by the author of this report on {saved.created[:10]}, valued by one method of the model ({saved.method}). "
              "They are not part of the fair value."])


def add_scenarios(report: Report, ticker: str) -> None:
    """Section with the last bear, base and bull case the user saved for the company; nothing when there is none."""
    try:
        saved = journal.scenarios(ticker)
    except Exception:
        logger.exception("Saved scenarios of %s can not be read", ticker)
        return
    if saved:
        report.add_section(scenario_section(saved[0]))


def add_advantages(report: Report, ticker: str) -> None:
    """Section with the user's own words about the advantages of the company, marked as an opinion; nothing when there are none."""
    try:
        found = journal.advantages(ticker)
    except Exception:
        logger.exception("The text about the advantages of %s can not be read", ticker)
        return
    if found:
        report.add_section(ReportSection("Advantages of the Business", text=[
            f"Opinion of the author of this report, written on {found[0][:10]}. It is not a figure and not part of the fair value.", found[1]]))


def build_company_report(ticker: str, years: int = 3, include_valuation: bool = True, include_ratios: bool = True,
                         include_risk: bool = True, include_statements: bool = True,
                         include_charts: bool = True) -> Report:
    bundle = load_company(ticker, years)
    if not has_data(bundle):
        raise LookupError(f"No data is available for {ticker}.")
    report = ReportGenerator().company_report(
        ticker, bundle["company_info"], bundle["financial_data"], bundle["price_data"],
        valuation=run_valuation(bundle) if include_valuation else None,
        ratios=run_ratios(bundle) if include_ratios else None,
        risk=run_risk(bundle) if include_risk else None,
        include_statements=include_statements, include_charts=include_charts)
    add_scenarios(report, ticker)
    add_advantages(report, ticker)
    return report


def build_valuation_report(ticker: str, overrides: Optional[Mapping[str, Any]] = None,
                           include_charts: bool = True) -> Report:
    bundle = load_company(ticker, 1)
    if not has_data(bundle):
        raise LookupError(f"No data is available for {ticker}.")
    valuation = run_valuation(bundle, **dict(overrides or {}))
    if not valuation:
        raise RuntimeError(f"The valuation of {ticker} could not be completed.")
    report = ReportGenerator().valuation_report(ticker, valuation, bundle["company_info"], bundle["price_data"],
                                                financial_data=bundle["financial_data"],
                                                include_charts=include_charts,
                                                sensitivity=run_sensitivity(bundle, valuation, overrides))
    add_scenarios(report, ticker)
    return report


def build_comparison(tickers: List[str]) -> Report:
    bar = st.progress(0.0, "Loading the companies ...")
    try:
        return report_templates.comparison_document(report_templates.load_peers(tickers), lambda share, name: bar.progress(share, f"Writing: {name} ..."))
    finally:
        bar.empty()


def build_sector(scheme: str, count: int = 12, value: bool = False) -> Report:
    bar = st.progress(0.0, "Loading the sector ...")
    try:
        return report_templates.sector_document(report_templates.load_sector(
            scheme, load_prices, count, value, lambda share, name: bar.progress(share, f"{name} ...")))
    finally:
        bar.empty()


def build_dossier(ticker: str, documents: bool = True) -> Report:
    """All chapters; with ``documents`` the filings are read first, as the pages do on a button."""
    bar = st.progress(0.0, "Loading the company ...")
    try:
        if documents:
            dossier.read_documents(dossier.load(ticker), lambda share, name: bar.progress(share / 2, f"Reading: {name.lower()} ..."))
        return dossier.dossier(dossier.load(ticker), lambda share, name: bar.progress(0.5 + share / 2, f"Writing: {name} ..."))
    finally:
        bar.empty()


def build_passport(ticker: str) -> Report:
    return dossier.passport_document(dossier.load(ticker))


def render_report_files(report: Report) -> Dict[str, Any]:
    """Render every available format; returns ``{"files": {fmt: bytes}, "errors": {fmt: message}}``."""
    files, errors = report.render_all(available_formats())
    for fmt in FORMAT_ORDER:
        if fmt not in files and fmt not in errors:
            errors[fmt] = "not available in this installation"
    return {"files": files, "errors": errors}


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def _results() -> Dict[str, Dict[str, Any]]:
    if RESULTS_KEY not in st.session_state:
        st.session_state[RESULTS_KEY] = {}
    return st.session_state[RESULTS_KEY]


def _ticker_input(key: str, label: str = "Ticker symbol") -> str:
    if key not in st.session_state:
        st.session_state[key] = get_active_ticker(DEFAULT_TICKER)
    raw = st.text_input(label, key=key, max_chars=15)
    ticker = str(raw or "").strip().upper()
    if ticker and not _TICKER_PATTERN.match(ticker):
        st.warning(f"'{raw}' does not look like a valid ticker symbol.")
        return ""
    return ticker


def _subject(params: Optional[Mapping[str, Any]]) -> tuple:
    """What a report is about, without its options."""
    return tuple(str((params or {}).get(key)) for key in ("ticker", "tickers", "sector"))


def _generate(report_type: str, params: Mapping[str, Any], builder: Callable[[], Report]) -> None:
    """Build and render a report, storing the outcome (or a friendly error) in session state."""
    prefix = f"reports_{report_type.lower()}"
    previous = dict(_results().get(report_type) or {})
    previous["template"] = (st.session_state.get(f"{prefix}_c_template")
                            or (previous.get("layout") or {}).get("template", report_builder.NO_TEMPLATE))
    report_builder.reset_widgets(prefix)
    with st.spinner("Generating report ..."):
        try:
            base = builder()
            layout = report_builder.first_layout(report_type, base, previous.get("template"))
            if _subject(previous.get("params")) == _subject(params):
                layout = report_builder.keep_own_text(layout, previous)
            report = report_builder.arranged(base, layout)
            outcome = {"base": base, "report": report, "layout": layout, "params": dict(params),
                       "draft": report_layout.draft_conclusions(base), **render_report_files(report)}
        except (LookupError, RuntimeError) as exc:
            outcome = {"error": str(exc), "params": dict(params)}
        except Exception:
            logger.exception("%s report generation failed", report_type)
            outcome = {"error": "The report could not be generated because of an unexpected error.",
                       "params": dict(params)}
    _results()[report_type] = outcome
    st.rerun()  # without the progress bar above it "Customise" keeps its place, so it stays open at the first click inside


def _dossier_form() -> None:
    ticker = _ticker_input("reports_dossier_ticker")
    documents = st.toggle("Read the filings", value=True, key="reports_dossier_documents",
                          help="Segments, new risks, red flags from documents, known investors and the value of past years. The first time takes "
                               "a minute or two. Without it these parts say “No data”, unless they were read before.")
    params = {"ticker": ticker, "documents": documents}
    if st.button("Generate dossier", type="primary", key="reports_dossier_generate", disabled=not ticker):
        _generate("Dossier", params, lambda: build_dossier(ticker, documents))
    _render_result("Dossier", params)


def _passport_form() -> None:
    ticker = _ticker_input("reports_passport_ticker")
    params = {"ticker": ticker}
    if st.button("Generate passport", type="primary", key="reports_passport_generate", disabled=not ticker):
        _generate("Passport", params, lambda: build_passport(ticker))
    _render_result("Passport", params)


def _note_form() -> None:
    ticker = _ticker_input("reports_note_ticker")
    place = st.selectbox("Report", range(report_review.SHOWN), key="reports_note_place",
                         format_func=lambda n: "The last one" if n == 0 else "The one before the last" if n == 1 else f"{n} reports before the last")
    params = {"ticker": ticker, "place": place}
    if st.button("Generate note", type="primary", key="reports_note_generate", disabled=not ticker):
        _generate("Note", params, lambda: report_templates.note_document(report_templates.load_note(ticker, place)))
    _render_result("Note", params)


def _workbook_form() -> None:
    ticker = _ticker_input("reports_workbook_ticker")
    params = {"ticker": ticker}
    if st.button("Generate workbook", type="primary", key="reports_workbook_generate", disabled=not ticker):
        with st.spinner("Writing the workbook ..."):
            try:
                outcome = {"ticker": ticker, "file": company_workbook.build(company_workbook.load(ticker)), "day": f"{datetime.now():%Y-%m-%d}"}
            except LookupError as exc:
                outcome = {"error": str(exc)}
            except Exception:
                logger.exception("Workbook of %s not written", ticker)
                outcome = {"error": "The workbook could not be written because of an unexpected error."}
        _results()["Workbook"] = {**outcome, "params": params}
    outcome = _results().get("Workbook")
    if not outcome:
        return
    if outcome["params"] != params:
        st.info("Showing the last workbook. Click the generate button to apply the current settings.")
    if outcome.get("error"):
        st.warning(outcome["error"])
        return
    title, name = f"{outcome['ticker']} workbook", f"{outcome['ticker']}_workbook_{outcome['day']}.xlsx"
    st.success(f"Workbook ready: {outcome['ticker']}")
    buttons = st.container(horizontal=True)
    buttons.download_button(EXPORT_FORMATS["excel"].label, data=outcome["file"], file_name=name, mime=EXPORT_FORMATS["excel"].mime,
                            key="reports_workbook_download", on_click="ignore", icon=":material/download:")
    if buttons.button("Save to library", key="reports_workbook_save", icon=":material/bookmark_add:",
                      help="Keeps this file on this computer, as it is now."):
        report_library.save("Workbook", title, {"excel": outcome["file"]}, {"excel": name})
        st.toast("Workbook saved to the library.")
    st.caption("Begin with the sheet Contents. Blue cells are inputs; the sheet Checks says whether the forecast balances. The cash flow model in it is "
               "the DCF tab with nothing changed, one part of our fair value. For research and education only, not investment advice.")


def _company_form() -> None:
    ticker = _ticker_input("reports_company_ticker")
    years = st.select_slider("Price history (years)", options=[1, 2, 3, 5], value=3, key="reports_company_years")
    cols = st.columns(5)
    options = {
        "valuation": cols[0].checkbox("Valuation", value=True, key="reports_company_inc_valuation"),
        "ratios": cols[1].checkbox("Ratios", value=True, key="reports_company_inc_ratios"),
        "risk": cols[2].checkbox("Risk", value=True, key="reports_company_inc_risk"),
        "statements": cols[3].checkbox("Statements", value=True, key="reports_company_inc_statements"),
        "charts": cols[4].checkbox("Charts", value=True, key="reports_company_inc_charts"),
    }
    params = {"ticker": ticker, "years": years, **options}
    if st.button("Generate company report", type="primary", key="reports_company_generate", disabled=not ticker):
        _generate("Company", params, lambda: build_company_report(
            ticker, years, options["valuation"], options["ratios"], options["risk"], options["statements"],
            options["charts"]))
    _render_result("Company", params)


def _valuation_form() -> None:
    ticker = _ticker_input("reports_valuation_ticker")
    override = st.toggle("Override DCF assumptions", value=False, key="reports_valuation_override")
    overrides: Dict[str, Any] = {}
    if override:
        cols = st.columns(3)
        overrides["discount_rate"] = cols[0].slider("Discount rate (%)", 5.0, 20.0, 10.0, 0.5,
                                                    key="reports_valuation_discount") / 100
        overrides["terminal_growth"] = cols[1].slider("Terminal growth (%)", 0.0, 5.0, 2.5, 0.1,
                                                      key="reports_valuation_terminal") / 100
        overrides["forecast_years"] = cols[2].slider("Forecast years", 3, 10, 5,
                                                     key="reports_valuation_years")
    charts = st.checkbox("Include charts", value=True, key="reports_valuation_charts")
    params = {"ticker": ticker, "overrides": overrides, "charts": charts}
    if st.button("Generate valuation report", type="primary", key="reports_valuation_generate", disabled=not ticker):
        _generate("Valuation", params, lambda: build_valuation_report(ticker, overrides, charts))
    _render_result("Valuation", params)


def _comparison_form() -> None:
    symbols = [c["symbol"] for c in UNIVERSE]
    names = {c["symbol"]: c["name"] for c in UNIVERSE}
    if "reports_comparison_tickers" not in st.session_state:
        active = get_active_ticker(DEFAULT_TICKER)
        default = [active] if active in symbols else []
        default += [s for s in ("AAPL", "MSFT", "GOOGL") if s not in default]
        st.session_state["reports_comparison_tickers"] = default[:3]
    selected = st.multiselect("Companies", options=symbols, key="reports_comparison_tickers",
                              format_func=lambda s: f"{s} - {names.get(s, s)}",
                              max_selections=MAX_COMPANIES)
    extra_raw = st.text_input("Other tickers (comma separated)", key="reports_comparison_extra",
                              placeholder="e.g. SHOP, ASML")
    extra = [t.strip().upper() for t in str(extra_raw or "").split(",") if t.strip()]
    invalid = [t for t in extra if not _TICKER_PATTERN.match(t)]
    if invalid:
        st.warning("Ignoring invalid tickers: " + ", ".join(invalid))
    tickers = list(dict.fromkeys(list(selected) + [t for t in extra if t not in invalid]))[:MAX_COMPANIES]
    params = {"tickers": tickers}
    if len(tickers) < 2:
        st.caption("Select at least two companies.")
    st.caption("A company that was not opened today takes about ten seconds.")
    if st.button("Generate comparison report", type="primary", key="reports_comparison_generate", disabled=len(tickers) < 2):
        _generate("Comparison", params, lambda: build_comparison(tickers))
    _render_result("Comparison", params)


def _sector_form() -> None:
    sector = st.selectbox("Sector", sm.SCHEMES, key="reports_sector_name")
    count = st.slider("Companies in the list of the largest", min_value=5, max_value=25, value=12, key="reports_sector_count")
    value = st.toggle("Our value of these companies", value=False, key="reports_sector_valuation",
                      help="Loads the statements of each company: about five seconds for one that was not opened today.")
    params = {"sector": sector, "count": count, "valuation": value}
    if st.button("Generate sector report", type="primary", key="reports_sector_generate"):
        _generate("Sector", params, lambda: build_sector(sector, count, value))
    _render_result("Sector", params)


def _render_result(report_type: str, current_params: Mapping[str, Any]) -> None:
    outcome = _results().get(report_type)
    if not outcome:
        return
    prefix = f"reports_{report_type.lower()}"
    if dict(outcome.get("params") or {}) != dict(current_params):
        st.info("Showing the last generated report. Click the generate button to apply the current settings.")
    if outcome.get("error"):
        st.warning(outcome["error"])
        return
    report: Report = outcome["report"]
    files: Dict[str, bytes] = outcome.get("files") or {}
    st.success(f"Report ready: {report.title}")
    if report.metadata.get("missing"):
        st.caption("No data for: " + ", ".join(report.metadata["missing"]))
    formats = [f for f in FORMAT_ORDER if f in files]
    buttons = st.container(horizontal=True)  # wraps instead of cutting the labels
    generator = ReportGenerator()
    for fmt in formats:
        spec = EXPORT_FORMATS[fmt]
        buttons.download_button(spec.label, data=files[fmt], file_name=generator.file_name(report, fmt),
                                mime=spec.mime, key=f"{prefix}_download_{fmt}", on_click="ignore",
                                icon=":material/download:")
    if files and buttons.button("Save to library", key=f"{prefix}_save", icon=":material/bookmark_add:",
                                help="Keeps these files on this computer, as they are now."):
        report_library.save(report_type, report.title, files,
                            {fmt: generator.file_name(report, fmt) for fmt in files})
        st.toast("Report saved to the library.")
    if buttons.button("Clear", key=f"{prefix}_clear"):
        _results().pop(report_type, None)
        st.rerun()
    unavailable = {f: e for f, e in (outcome.get("errors") or {}).items()}
    if unavailable:
        st.caption("Unavailable formats: " + "; ".join(f"{EXPORT_FORMATS[f].label} ({e})"
                                                       for f, e in unavailable.items()))
    with st.expander("Customise", icon=":material/tune:"):
        report_builder.render_builder(report_type, prefix, outcome, render_report_files)
    with st.expander("Preview", expanded=True):
        _preview(report, prefix)


def _preview(report: Report, prefix: str) -> None:
    st.markdown(f"### {report.title}")
    if report.subtitle:
        st.caption(report.subtitle)
    for i, (section, level) in enumerate(report.blocks()):
        st.markdown(f"{'#' * (level + 3)} {plain_text(section.title)}")
        for text in section.text:
            st.markdown(plain_text(text))
        if section.metrics:
            metrics = section.formatted_metrics()
            st.dataframe(pd.DataFrame({"Metric": list(metrics), "Value": list(metrics.values())}),
                         hide_index=True, key=f"{prefix}_preview_metrics_{i}")
        table = section.display_table()
        if table is not None:
            st.dataframe(table, hide_index=not section.table_index, key=f"{prefix}_preview_table_{i}")
        if section.image:
            st.image(section.image, caption=plain_text(section.image_caption) or None)
        if section.source:
            source = plain_text(f"Source: {section.source}")
            st.caption(f"[{source}]({section.link})" if section.link else source)
    if report.appendix:
        st.caption("Also included in the Excel, CSV and JSON downloads: " + ", ".join(report.appendix))
    st.caption(report.disclaimer)


def _render_library() -> None:
    """Saved reports: download the original files or delete them."""
    saved = report_library.saved_reports()
    if not saved:
        return
    with st.expander(f"Saved reports ({len(saved)})", icon=":material/bookmarks:"):
        by_id = {item.folder.name: item for item in saved}
        chosen = st.selectbox("Saved report", list(by_id), key="reports_library_pick",
                              format_func=lambda key: f"{by_id[key].saved:%Y-%m-%d %H:%M} · {by_id[key].title}")
        item = by_id[chosen]
        st.caption(f"{item.report_type} report. The files are as they were on that day and are not updated.")
        buttons = st.container(horizontal=True)
        for fmt in (f for f in FORMAT_ORDER if f in item.files):
            spec = EXPORT_FORMATS[fmt]
            buttons.download_button(spec.label, data=item.read(fmt), file_name=item.files[fmt], mime=spec.mime,
                                    key=f"reports_library_{fmt}", on_click="ignore", icon=":material/download:")
        with buttons.popover("Delete", icon=":material/delete:"):
            st.markdown("Delete this saved report for good?")
            if st.button("Yes, delete", key="reports_library_delete", type="primary"):
                report_library.delete(item)
                st.rerun()


def run_reports_page() -> None:
    """Render the reports page."""
    st.title("Reports")
    st.markdown("Generate analysis reports and download them as PDF, PowerPoint, Excel, CSV, JSON or HTML.")
    report_type = st.radio("Report type", list(REPORT_TYPES), horizontal=True, key="reports_type")
    st.caption(REPORT_TYPES[report_type])
    forms = {"Dossier": _dossier_form, "Passport": _passport_form, "Note": _note_form, "Comparison": _comparison_form, "Sector": _sector_form,
             "Workbook": _workbook_form, "Company": _company_form, "Valuation": _valuation_form}
    try:
        forms[report_type]()
        _render_library()
    except Exception:  # never show a traceback to users
        logger.exception("Reports page failed")
        st.error("The reports page encountered an unexpected error. Please try different settings.")


if __name__ == "__main__":  # pragma: no cover
    run_reports_page()
