"""13F positions of known investors, owners above 5 % and the CUSIP map (offline, SPEC AC56.1-56.3)."""

import json
from datetime import date

import pytest

from StockAnalysisSystem.src.utils import cusip_map, sec_edgar, user_store
from StockAnalysisSystem.src.utils import holdings_13f as h

APPLE, SISTER, NOTE = "037833100", "037833209", "037833AB1"
MANAGER = h.Manager("Jane Doe", "Doe Capital", [1])


def _report(rows, amendment="", prefix="ns1:"):
    """Text of a 13F filing; ``rows`` are (cusip, issuer, class, shares, value, put or call, unit)."""
    lines = "".join(
        f"<{prefix}infoTable><{prefix}nameOfIssuer>{issuer}</{prefix}nameOfIssuer><{prefix}titleOfClass>{title}"
        f"</{prefix}titleOfClass><{prefix}cusip>{cusip}</{prefix}cusip><{prefix}value>{value}</{prefix}value>"
        f"<{prefix}shrsOrPrnAmt><{prefix}sshPrnamt>{shares}</{prefix}sshPrnamt><{prefix}sshPrnamtType>{unit}"
        f"</{prefix}sshPrnamtType></{prefix}shrsOrPrnAmt>{f'<{prefix}putCall>{option}</{prefix}putCall>' if option else ''}"
        f"</{prefix}infoTable>" for cusip, issuer, title, shares, value, option, unit in rows)
    cover = f"<amendmentType>{amendment}</amendmentType>" if amendment else ""
    return (f"<XML>{cover}</XML><XML><{prefix}informationTable xmlns:ns1=\"http://x\" xmlns=\"http://x\">{lines}"
            f"</{prefix}informationTable></XML>")


def _row(cusip=APPLE, issuer="APPLE INC", shares=100, value=20000, title="COM", option="", unit="SH"):
    return cusip, issuer, title, shares, value, option, unit


def _loaded(status=h.FILES, **quarters):
    """Loaded data of one manager: quarter -> rows [cusip, issuer, class, kind, shares, value]."""
    data = {q.replace("_", "-")[1:]: rows for q, rows in quarters.items()}
    return [{"status": status, "filed": {q: q for q in data}, "quarters": data}]


@pytest.fixture(autouse=True)
def service(monkeypatch):
    """OpenFIGI knows Apple, its sister class and a bank."""
    known = {APPLE: "AAPL", SISTER: "AAPL-B", "060505104": "BAC"}
    monkeypatch.setattr(cusip_map, "tickers", lambda cusips: {c: known.get(c) for c in cusips})


# ---------------------------------------------------------------------------
# One report
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("prefix", ["", "ns1:"])
def test_lines_of_one_security_are_added_and_options_kept_apart(prefix):
    text = _report([_row(), _row(shares=50, value=10000), _row(option="Put", shares=70), _row(unit="PRN", shares=9)], prefix=prefix)
    found = {row[3]: row[4] for row in h.parse_13f(text)["rows"]}
    assert found == {"": 150, "Put": 70, "PRN": 9}


def test_report_without_a_table_is_empty():
    assert h.parse_13f("<amendmentType>RESTATEMENT</amendmentType>") == {"amendment": "RESTATEMENT", "rows": []}


@pytest.mark.parametrize("filed, value, unit", [("2022-11-14", 20, 1000), ("2023-02-14", 20000, 1), ("2023-02-14", 20, 1000)])
def test_unit_of_the_values(filed, value, unit):
    assert h.value_unit([[APPLE, "APPLE", "COM", "", 100.0, float(value)]], filed) == unit


def _merged(*reports):
    rows = h._merge([{"filed": "2024-05-15", "cik": 1, "amendment": "", **r} for r in reports])
    return {row[0]: row[4] for row in rows}


def test_amendments():
    first = {"rows": [["A", "a", "COM", "", 10.0, 1000.0], ["B", "b", "COM", "", 5.0, 1000.0]]}
    added = {"rows": [["C", "c", "COM", "", 1.0, 1000.0]], "amendment": "NEW HOLDINGS"}
    again = {"rows": [*first["rows"], *added["rows"]], "amendment": "NEW HOLDINGS"}
    restated = {"rows": [["A", "a", "COM", "", 11.0, 1000.0]], "amendment": "RESTATEMENT"}
    assert _merged(first, added) == {"A": 10, "B": 5, "C": 1}
    assert _merged(first, again) == {"A": 10, "B": 5, "C": 1}, "a full list under the name of new holdings is not added"
    assert _merged(first, restated) == {"A": 11}


def test_two_entities_of_one_manager_are_joined():
    parent = {"rows": [["Z", "z", "COM", "", 7.0, 1000.0], ["A", "a", "COM", "", 10.0, 1000.0]], "cik": 2}
    assert _merged({"rows": [["A", "a", "COM", "", 10.0, 1000.0]]}, parent) == {"A": 10, "Z": 7}


# ---------------------------------------------------------------------------
# Calendar and status
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("today, quarter", [
    (date(2026, 12, 27), "2026-09-30"), (date(2026, 11, 13), "2026-06-30"), (date(2026, 11, 14), "2026-09-30"),
    (date(2027, 2, 14), "2026-12-31")])
def test_last_due_quarter(today, quarter):
    assert h.last_due_quarter(today) == quarter


def test_status_of_a_manager():
    today = date(2026, 12, 27)

    def status(form, quarter, held=()):
        return h._status([{"form": form, "report_date": quarter}], dict.fromkeys(held, []), today)

    assert status("13F-HR", "2026-09-30", ["2026-09-30"]) == h.FILES
    assert status("13F-HR", "2026-06-30", ["2026-06-30"]) == h.FILES, "one late quarter is no stop"
    assert status("13F-HR", "2026-03-31", ["2026-03-31"]) == h.STOPPED
    assert status("13F-NT", "2026-09-30", ["2025-09-30"]) == h.REPORTS_ELSEWHERE
    assert h._status([], {}, today) == h.NOT_LOADED


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------
def _positions(loaded, ticker="AAPL", names=("Apple Inc.",), splits=()):
    return h.company_positions(ticker, list(names), [MANAGER], loaded, splits)


def test_position_change_weight_and_quarters():
    other = ["594918104", "MICROSOFT CORP", "COM", "", 10.0, 60000.0]
    found = _positions(_loaded(
        q2026_09_30=[[APPLE, "APPLE INC", "COM", "", 120.0, 40000.0], other],
        q2026_06_30=[[APPLE, "APPLE INC", "COM", "", 100.0, 30000.0], other],
        q2026_03_31=[other]))[0]
    assert (found.shares, found.change, found.change_shares, found.quarters_held) == (120, "Added", 20, 2)
    assert found.change_pct == pytest.approx(0.2) and found.weight == pytest.approx(0.4) and not found.held_at_least


@pytest.mark.parametrize("now, before, word", [(100, None, "No earlier report"), (100, 0, "New"), (0, 100, "Sold out"),
                                               (100, 100, "Unchanged"), (50, 100, "Reduced"), (0, 0, "Options only")])
def test_words_of_change(now, before, word):
    assert h.change_since(now, before)[0] == word


def test_split_is_no_purchase():
    loaded = _loaded(q2026_09_30=[[APPLE, "APPLE INC", "COM", "", 400.0, 40000.0]],
                     q2026_06_30=[[APPLE, "APPLE INC", "COM", "", 100.0, 40000.0]])
    assert _positions(loaded)[0].change == "Added"
    found = _positions(loaded, splits=[["2026-08-31", 4.0], ["2020-08-31", 4.0]])[0]
    assert found.change == "Unchanged" and found.held_at_least and found.history["2026-06-30"] == 400


def test_options_do_not_count_as_shares_or_in_the_weight():
    found = _positions(_loaded(q2026_09_30=[[APPLE, "APPLE INC", "COM", "", 10.0, 1000.0],
                                            [APPLE, "APPLE INC", "COM", "Put", 500.0, 99000.0]]))[0]
    assert found.shares == 10 and found.puts == 500 and found.weight == pytest.approx(1.0)


def test_nobody_holds_the_company():
    assert _positions(_loaded(q2026_09_30=[["060505104", "BANK AMER CORP", "COM", "", 5.0, 100.0]])) == []
    assert _positions([{"status": h.NOT_LOADED, "filed": {}, "quarters": {}}]) == []


def test_sister_class_has_its_own_line():
    found = _positions(_loaded(q2026_09_30=[[APPLE, "APPLE INC", "CL A", "", 10.0, 2000.0],
                                            [SISTER, "APPLE INC", "CL B", "", 5.0, 900.0]]))
    assert [p.ticker for p in found] == ["AAPL", "AAPL-B"]


def test_unknown_cusip_counts_by_name_only_at_the_same_price():
    def lines(price, title="COM", issuer="APPLE INC"):
        return h.company_lines(_loaded(q2026_09_30=[
            [APPLE, "APPLE INC", "COM", "", 10.0, 2000.0], ["111111111", issuer, title, "", 10.0, price * 10.0]]),
            "AAPL", ["Apple Inc."])

    assert lines(200)["111111111"] == ("AAPL", True)
    assert "111111111" not in lines(84), "a preferred share"
    assert "111111111" not in lines(200, title="NOTE 2.5% 2030") and "111111111" not in lines(200, issuer="APPLE HOSPITALITY REIT")


def test_a_missing_quarter_is_no_sale_and_no_purchase():
    row = [APPLE, "APPLE INC", "COM", "", 100.0, 1000.0]
    found = _positions(_loaded(q2026_09_30=[row], q2026_03_31=[[*row[:4], 10.0, 100.0]]))[0]
    assert found.change == "No earlier report" and found.quarters_held == 1 and found.held_at_least


# ---------------------------------------------------------------------------
# List of managers
# ---------------------------------------------------------------------------
def test_shipped_list_and_own_list(monkeypatch, tmp_path):
    monkeypatch.setattr(user_store, "USER_DIR", tmp_path)
    shipped = h.load_managers()
    assert len(shipped) == 20 and all(m.ciks and m.firm for m in shipped)
    assert len({c for m in shipped for c in m.ciks}) == sum(len(m.ciks) for m in shipped)
    h.save_managers([MANAGER])
    assert h.load_managers() == [MANAGER]
    user_store.save(h.USER_FILE, {"managers": [{"investor": "x"}]})
    assert h.load_managers() == shipped
    h.save_managers([])
    assert h.load_managers() == shipped


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@pytest.fixture
def edgar(monkeypatch, tmp_path):
    """EDGAR with a dictionary of documents by accession number."""
    filings, texts, asked = [], {}, []
    monkeypatch.setattr(sec_edgar.config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(sec_edgar.config, "OFFLINE_MODE", False)
    monkeypatch.setattr(sec_edgar, "is_configured", lambda: True)
    monkeypatch.setattr(sec_edgar, "get_cik", lambda ticker: "0000000009")

    def fetch_json(url):
        columns = {"form": "form", "filingDate": "filed", "reportDate": "report_date", "accessionNumber": "accession",
                   "fileNumber": "file_number"}
        return {"name": "Apple Inc.", "formerNames": [{"name": "APPLE COMPUTER INC"}],
                "filings": {"recent": {c: [f.get(k, "") for f in filings] for c, k in columns.items()}}}

    def fetch_text(url):
        asked.append(url)
        return texts[url.rsplit("/", 1)[1].removesuffix(".txt")]

    monkeypatch.setattr(sec_edgar, "_fetch_json", fetch_json)
    monkeypatch.setattr(sec_edgar, "_fetch_text", fetch_text)
    return filings, texts, asked


def test_quarters_are_loaded_once(edgar):
    filings, texts, asked = edgar
    due = h.last_due_quarter()
    filings += [{"form": "13F-HR", "filed": due, "report_date": due, "accession": "a-1"},
                {"form": "4", "filed": due, "report_date": due, "accession": "a-2"}]
    texts["a-1"] = _report([_row()])
    for _ in range(2):
        found = h.load_quarters([MANAGER])[0]
        assert found["status"] == h.FILES and found["quarters"][due][0][4] == 100
    assert len(asked) == 1


def test_a_report_that_cannot_be_read_is_not_kept(edgar):
    filings, texts, asked = edgar
    due = h.last_due_quarter()
    filings.append({"form": "13F-HR", "filed": due, "report_date": due, "accession": "a-1"})
    texts["a-1"] = "<informationTable><infoTable></informationTable>"
    found = h.load_quarters([MANAGER])[0]
    assert found["status"] == h.NOT_LOADED and found["unread"] == [due]
    texts["a-1"] = _report([_row()])
    assert h.load_quarters([MANAGER])[0]["quarters"]


# ---------------------------------------------------------------------------
# Owners above 5 %
# ---------------------------------------------------------------------------
def _schedule(holder, percent, issuer="Apple Inc", shares="100.00"):
    return (f"FILED BY:\n COMPANY DATA:\n COMPANY CONFORMED NAME:\t{holder.upper()}\n<formData><issuerName>{issuer}</issuerName>"
            f"<eventDateRequiresFilingThisStatement>03/31/2026</eventDateRequiresFilingThisStatement>"
            f"<coverPageHeaderReportingPersonDetails><reportingPersonName>Small part</reportingPersonName><classPercent>0</classPercent>"
            f"</coverPageHeaderReportingPersonDetails><coverPageHeaderReportingPersonDetails><reportingPersonName>{holder}"
            f"</reportingPersonName><reportingPersonBeneficiallyOwnedAggregateNumberOfShares>{shares}"
            f"</reportingPersonBeneficiallyOwnedAggregateNumberOfShares><classPercent>{percent}</classPercent>"
            f"</coverPageHeaderReportingPersonDetails></formData>")


def test_schedule_in_xml_and_in_text():
    found = h.parse_schedule(_schedule("Fund &amp; Co", "7.48"))
    assert found == {"holder": "Fund & Co", "filer": "FUND & CO", "percent": pytest.approx(0.0748), "shares": 100.0, "event": "2026-03-31",
                     "issuer": "Apple Inc"}
    old = ("FILED BY:\n COMPANY CONFORMED NAME:\t\tOLD FUND INC\n<p>(Name of Issuer) Apple Inc</p><td>11. PERCENT OF CLASS REPRESENTED"
           " BY AMOUNT IN ROW 9</td><td>&nbsp;5.8%</td> PERCENT OF CLASS REPRESENTED BY AMOUNT IN ROW (9) Less than 0.1%")
    found = h.parse_schedule(old)
    assert found["holder"] == "OLD FUND INC" and found["percent"] == pytest.approx(0.058) and "Apple" in found["issuer"]
    item_4 = h.parse_schedule("FILED BY:\n COMPANY CONFORMED NAME: FMR LLC\n(b) Percent of Class: 4.069% (c) Number")
    assert item_4["percent"] == pytest.approx(0.04069)
    assert h.parse_schedule("nothing")["percent"] is None


def test_large_holders(edgar):
    filings, texts, _ = edgar
    today = date(2026, 12, 27)

    def add(number, holder, percent, filed, form="SCHEDULE 13G", file_number="005-1", **more):
        filings.append({"form": form, "filed": filed, "accession": number, "file_number": file_number})
        texts[number] = _schedule(holder, percent, **more)

    add("n1", "Active LLC", "9.0", "2026-10-01", "SCHEDULE 13D/A")
    add("n2", "Big Fund", "7.0", "2026-05-01", shares="70")
    add("n3", "Big Fund Inc.", "8.0", "2025-05-01")
    add("n4", "Gone Fund", "0", "2026-03-01")
    add("n5", "Gone Fund", "6.0", "2025-03-01")
    add("n6", "Own purchase", "12", "2026-03-01", file_number="")
    add("n7", "Wrong company", "69.6", "2026-03-01", issuer="Imperial Oil Limited")
    add("n8", "Ancient", "20", "2019-03-01")
    found = h.large_holders("AAPL", today)
    assert list(found["holder"]) == ["Active LLC", "Big Fund"] and list(found["kind"]) == ["Active (13D)", "Passive (13G)"]
    assert found["percent"].tolist() == pytest.approx([0.09, 0.07]) and found["url"][0].endswith("n1-index.htm")


def test_large_holders_count_what_was_not_loaded(edgar):
    filings, _, _ = edgar
    filings.append({"form": "SCHEDULE 13G", "filed": "2026-10-01", "accession": "lost", "file_number": "005-1"})
    found = h.large_holders("AAPL", date(2026, 12, 27))
    assert found.empty and found.attrs["unread"] == 1


def test_large_holders_without_edgar(monkeypatch):
    monkeypatch.setattr(sec_edgar, "get_cik", lambda ticker: None)
    assert h.large_holders("ZZZ").empty


# ---------------------------------------------------------------------------
# CUSIP map
# ---------------------------------------------------------------------------
@pytest.fixture
def figi(monkeypatch, tmp_path):
    import importlib
    module = importlib.reload(cusip_map)
    monkeypatch.setattr(module.config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(module.config, "OFFLINE_MODE", False)
    asked = []

    def request(cusips):
        asked.append(list(cusips))
        return [{"data": [{"ticker": "BRK/B"}]} if c.startswith("08") else {"warning": "No identifier found."} for c in cusips]

    monkeypatch.setattr(module, "_request", request)
    return module, asked


def test_tickers_are_asked_in_tens_and_kept(figi):
    module, asked = figi
    cusips = ["084670702"] + [f"9999999{i:02d}" for i in range(11)]
    found = module.tickers(cusips)
    assert found["084670702"] == "BRK-B" and found["999999900"] is None and [len(a) for a in asked] == [10, 2]
    assert module.tickers(cusips) == found and len(asked) == 2
    saved = json.loads(module._path().read_text())
    assert saved["999999900"][0] is None


def test_service_down_leaves_cusips_out(figi, monkeypatch):
    module, _ = figi
    monkeypatch.setattr(module, "_request", lambda cusips: 1 / 0)
    assert module.tickers(["084670702"]) == {}


@pytest.mark.parametrize("line, name, loose, strict", [
    ("LILLY ELI & CO", "Eli Lilly and Company", True, True), ("BANK AMER CORP", "Bank of America Corporation", True, True),
    ("EXXON MOBIL CORP", "ExxonMobil Holdings Corporation", True, True), ("MCDONALDS CORP", "McDonald's Corporation", True, True),
    ("APPLE HOSPITALITY REIT INC", "Apple Inc.", True, False), ("DISNEY WALT CO", "The Walt Disney Company", True, True),
    ("AMERICAN EXPRESS CO", "Apple Inc.", False, False)])
def test_names(line, name, loose, strict):
    assert cusip_map.could_be(line, [name]) == loose and cusip_map.same_name(line, [name]) == strict
