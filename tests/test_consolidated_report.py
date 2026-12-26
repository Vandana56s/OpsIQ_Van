
from evaluation.consolidated_report import (
    find_latest_report,
    load_report,
    format_value,
    build_consolidated_report,
    generate_markdown,
)


def test_missing_report(tmp_path):

    assert find_latest_report(
        tmp_path,
        "summary.json"
    ) is None


def test_latest_report(tmp_path):

    old = tmp_path / "20261225_100000"

    new = tmp_path / "20261226_100000"

    old.mkdir()
    new.mkdir()

    (old / "summary.json").write_text("{}")

    (new / "summary.json").write_text("{}")

    assert find_latest_report(
        tmp_path,
        "summary.json"
    ) == new / "summary.json"


def test_load_missing_report():

    assert load_report(None) is None


def test_load_json(tmp_path):

    path = tmp_path / "report.json"

    path.write_text('{"passed": true}')

    assert load_report(path) == {
        "passed": True
    }


def test_format_value():

    assert format_value(91.67, "%") == "91.67%"


def test_format_missing_value():

    assert format_value(None) == "Unavailable"


def test_missing_report_detection():

    reports = {
        "baseline": {
            "available": False,
            "data": None
        }
    }

    tests = {
        "passed": True,
        "summary": "10 passed"
    }

    result = build_consolidated_report(
        reports,
        tests
    )

    assert result["missing_reports"] == [
        "baseline"
    ]

    assert result["all_reports_available"] is False


def test_markdown_generation():

    reports = {
        name: {
            "available": False,
            "data": None
        }
        for name in [
            "original_baseline",
            "prompt_comparison",
            "unseen_evaluation",
            "grounded_evaluation"
        ]
    }

    tests = {
        "passed": True,
        "summary": "10 passed"
    }

    report = build_consolidated_report(
        reports,
        tests
    )

    markdown = generate_markdown(report)

    assert "OpsIQ" in markdown

    assert "10 passed" in markdown

    assert "Limitations" in markdown

    assert "Report unavailable" in markdown
