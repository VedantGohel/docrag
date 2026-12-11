"""Axis-read chart values scored against the filing's own return table (key-free, no files)."""

from __future__ import annotations

import pytest

from docrag.eval.axis_read import (
    AMBIGUOUS,
    LEGEND_MAPS,
    is_axis_read,
    match_series,
    parse_period,
    parse_return_table,
    same_period,
    score_chart,
    summarise,
)
from docrag.schemas import BBox, Element, ElementType, FigureData

BOX = BBox(l=0.1, t=0.1, r=0.9, b=0.5)


def chart(eid: str, page: int, table: list[list[str]]) -> Element:
    return Element(
        element_id=eid,
        doc_id=eid.split(":")[0],
        page=page,
        type=ElementType.FIGURE,
        bbox=BOX,
        figure=FigureData(chart_type="line", data_table=table),
    )


def table(eid: str, page: int, md: str) -> Element:
    return Element(
        element_id=eid,
        doc_id=eid.split(":")[0],
        page=page,
        type=ElementType.TABLE,
        bbox=BOX,
        table_markdown=md,
    )


@pytest.mark.parametrize(
    ("cell", "want"),
    [
        ("9/28/18", (2018, 9)),
        ("1/27/2019", (2019, 1)),
        ("12/18", (2018, 12)),
        ("Dec-18", (2018, 12)),
        ("July 2019", (2019, 7)),
        ("September 2018", (2018, 9)),
        ("2019", (2019, None)),
        ("12/31/2019", (2019, 12)),
        ("Cumulative Value of $100 Investment, through June 30 - 2018", (2018, 6)),
        ("Fiscal Years Ended January 31, 2023 2024 - 2019", (2019, 1)),
        ("Fiscal Years Ended January 31, 2023 2024", AMBIGUOUS),
        ("$ 100.00", None),
        ("Apple Inc.", None),
        ("S&P 500 Index", None),
    ],
)
def test_parse_period(cell: str, want: object) -> None:
    assert parse_period(cell) == want


def test_same_period_month_only_when_both_give_one() -> None:
    assert same_period((2018, 9), (2018, None)) and same_period((2018, 9), (2018, 9))
    assert not same_period((2018, 9), (2018, 12)) and not same_period((2018, 9), (2019, 9))


def test_parse_return_table_layouts() -> None:
    rows = parse_return_table(
        "| | September 2018 | September 2019 | September 2020 |\n|---|---|---|---|\n"
        "| Apple Inc. | $ 100 | $ 98 | $ 204 |\n| S&P 500 Index | $ 100 | $ 104 | $ 118 |"
    )
    assert rows is not None
    assert [p for _, p in rows["periods"]] == [(2018, 9), (2019, 9), (2020, 9)]
    assert rows["series"]["Apple Inc."] == ["$ 100", "$ 98", "$ 204"]
    # series in columns, periods down the first column (LLY)
    cols = parse_return_table(
        "| | Lilly | S&P 500 |\n|---|---|---|\n| Dec-18 | $ 100.00 | $ 100.00 |\n"
        "| Dec-19 | 116.15 | 131.49 |\n| Dec-20 | 152.23 | 155.68 |"
    )
    assert cols is not None
    assert [p for _, p in cols["periods"]] == [(2018, 12), (2019, 12), (2020, 12)]
    assert cols["series"] == {
        "Lilly": ["$ 100.00", "116.15", "152.23"],
        "S&P 500": ["$ 100.00", "131.49", "155.68"],
    }
    # header row in the middle, values offset by one column (JNJ 2024)
    mid = parse_return_table(
        "| | | | | |\n|---|---|---|---|---|\n| Johnson & Johnson | | | | |\n"
        "| 5-year CAGR | 5-year CAGR | | | |\n| | | 2019 | 2020 | 2021 |\n"
        "| Johnson & Johnson | | $100.00 | $110.85 | $123.54 |"
    )
    assert mid is not None and mid["series"] == {
        "Johnson & Johnson": ["$100.00", "$110.85", "$123.54"]
    }


def test_merged_header_years_inferred_from_order_only_when_consistent() -> None:
    md = (
        "| | FY - 2019 | FY - 2020 | FY - 2021 | FY 2023 2024 | FY 2023 2024 |\n"
        "|---|---|---|---|---|---|\n| Walmart Inc. | 100 | 120 | 148 | 153 | 177 |"
    )
    t = parse_return_table(md)
    assert t is not None and t["repaired"]
    assert [p[0] for _, p in t["periods"]] == [2019, 2020, 2021, 2022, 2023]
    gap = parse_return_table(md.replace("FY - 2021", "FY - 2025"))
    assert gap is not None and not gap["repaired"]
    assert [p[0] for _, p in gap["periods"]] == [2019, 2020, 2025]  # ambiguous columns dropped


def test_match_series_by_name_one_to_one() -> None:
    m = match_series(
        ["Cisco Systems, Inc.", "S&P 500", "S&P 500 Information Technology"],
        ["Cisco Systems, Inc.", "S&P 500", "S&P Information Technology"],
        None,
    )
    assert m["S&P 500"] == ("S&P 500", "name")
    assert m["S&P 500 Information Technology"] == ("S&P Information Technology", "name")
    # "Index", footnote marks and case do not matter; a weak overlap is not a match
    m2 = match_series(
        ["S&P 500", "Current Peer Group", "NASDAQ"],
        ["S&P 500 Index", "Current Peer Group (1)", "S&P Health Care Index"],
        None,
    )
    assert m2 == {
        "S&P 500": ("S&P 500 Index", "name"),
        "Current Peer Group": ("Current Peer Group (1)", "name"),
    }


def test_match_series_by_legend_for_style_names() -> None:
    legend = LEGEND_MAPS["UNH_2023:p26:figure0"]
    m = match_series(
        ["UnitedHealth Group", "S&P 500 Health Care", "Series (Triangle)", "Series (Circle)"],
        [
            "UnitedHealth Group",
            "S&P Health Care Index",
            "Dow Jones US Industrial Average",
            "S&P 500 Index",
        ],
        legend,
    )
    assert m["Series (Triangle)"] == ("S&P 500 Index", "legend")
    assert m["Series (Circle)"] == ("Dow Jones US Industrial Average", "legend")
    assert m["S&P 500 Health Care"] == ("S&P Health Care Index", "name")
    jnj = match_series(
        ["Black line", "Light gray line", "Red line"],
        ["Johnson & Johnson", "S&P 500 Index", "S&P Healthcare Equipment Index"],
        LEGEND_MAPS["JNJ_2023:p123:figure0"],
    )
    assert {k: v[0] for k, v in jnj.items()} == {
        "Black line": "S&P 500 Index",
        "Light gray line": "S&P Healthcare Equipment Index",
        "Red line": "Johnson & Johnson",
    }


FIVE = (
    "| | 2018 | 2019 | 2020 |\n|---|---|---|---|\n"
    "| Acme Corp | $100.00 | $110.00 | $150.00 |\n| S&P 500 Index | $100.00 | $131.00 | $155.00 |"
)
TEN = (
    "| | 2013 | 2018 | 2019 | 2020 |\n|---|---|---|---|---|\n"
    "| Acme Corp | $100.00 | $160.00 | $176.00 | $240.00 |\n"
    "| S&P 500 Index | $100.00 | $150.00 | $197.00 | $233.00 |"
)


def test_score_chart_picks_the_table_with_the_charts_base_period() -> None:
    """A five-year graph shares its later years with the ten-year table on the next page; the
    base period decides, not the overlap."""
    c = chart(
        "ACME_2023:p10:figure0",
        10,
        [
            ["Year", "Acme Corp", "S&P 500"],
            ["2018", "100", "100"],
            ["2019", "~112", "~131"],
            ["2020", "150", "~150"],
        ],
    )
    # the ten-year table is the nearer one: only the base period can pick the five-year table
    tabs = [table("ACME_2023:p10:table0", 10, TEN), table("ACME_2023:p11:table0", 11, FIVE)]
    r = score_chart(c, tabs)
    assert r["status"] == "scored" and r["table_id"] == "ACME_2023:p11:table0"
    assert r["n_base_excluded"] == 2  # the 100s at 2018
    assert r["n_untilded_excluded"] == 1  # "150" without '~'
    got = {(v["period"], v["table_series"]): (v["vlm"], v["filing"]) for v in r["values"]}
    assert got == {
        ("2019", "Acme Corp"): (112.0, 110.0),
        ("2019", "S&P 500 Index"): (131.0, 131.0),
        ("2020", "S&P 500 Index"): (150.0, 155.0),
    }
    s = summarise([r])
    assert s["values_scored"] == 3
    assert s["pct_within_tol"] == pytest.approx(100 * 2 / 3, abs=0.1)
    assert s["max_abs_rel_err"] == pytest.approx(5 / 155, abs=1e-4)
    assert s["worst"][0]["table_series"] == "S&P 500 Index"


def test_score_chart_unmeasured_reasons() -> None:
    c = chart(
        "ACME_2023:p10:figure0",
        10,
        [["Year", "Acme Corp"], ["2018", "100"], ["2019", "~112"], ["2020", "~150"]],
    )
    far = score_chart(c, [table("ACME_2023:p20:table0", 20, FIVE)])
    assert far["status"] == "unmeasured" and "no table of the chart's values" in far["reason"]
    other = score_chart(
        c, [table("ACME_2023:p10:table0", 10, FIVE.replace("Acme Corp", "Other Co"))]
    )
    assert "no series matched" in other["reason"]
    quarterly = chart(
        "ACME_2023:p10:figure1",
        10,
        [["Date", "Acme Corp"], ["2018", "100"], ["2018", "~105"], ["2019", "~110"]],
    )
    assert "not distinct dates" in score_chart(quarterly, [])["reason"]
    assert summarise([far])["charts_unmeasured"] == 1


def test_is_axis_read() -> None:
    axis = chart("A:p1:figure0", 1, [["Y", "a"], ["2018", "100"], ["2019", "~1"], ["2020", "~2"]])
    printed = chart("A:p1:figure1", 1, [["Y", "a"], ["2018", "100"], ["2019", "1"], ["2020", "2"]])
    assert is_axis_read(axis) and not is_axis_read(printed)
