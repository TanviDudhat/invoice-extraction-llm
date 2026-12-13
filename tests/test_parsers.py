%%writefile /content/drive/MyDrive/invoice-extraction-llm/tests/test_parsers.py
import pytest
from parsers import parse_amount, parse_number, parse_date, parse_name, get_text, build_record


def test_amount_eur():
    assert parse_amount("TOTAL : 972.30 EUR") == (972.3, "EUR")


def test_amount_dollar_sign_is_usd():
    assert parse_amount("BALANCE DUE : 774.49 $") == (774.49, "USD")


def test_amount_thousands_comma():
    assert parse_amount("TOTAL : 1,234.50 USD") == (1234.5, "USD")


def test_amount_skips_percentage():
    assert parse_amount("TAX(10%): 5.00 EUR") == (5.0, "EUR")


def test_amount_without_currency_gives_none():
    assert parse_amount("DISCOUNT(4.46%): (-) 21.24") is None


def test_number_removes_invoice_id():
    assert parse_number("INVOICE ID INV123") == "INV123"


def test_number_removes_invoice_hash():
    assert parse_number("Invoice # 456") == "456"


def test_number_keeps_plain_number():
    assert parse_number("INV07820771") == "INV07820771"


def test_number_only_prefix_gives_none():
    assert parse_number("INVOICE") is None


def test_date_converts_to_iso():
    assert parse_date("22-Jun-1998") == "1998-06-22"


def test_date_found_inside_label():
    assert parse_date("Due Date : 16-Aug-2016") == "2016-08-16"


def test_date_missing_gives_none():
    assert parse_date("no date here") is None


def test_date_impossible_day_raises():
    with pytest.raises(ValueError):
        parse_date("31-Feb-2020")


def test_name_strips_spaces():
    assert parse_name("  Acme Ltd  ") == "Acme Ltd"


def test_name_blank_gives_none():
    assert parse_name("   ") is None


def test_get_text_reads_text_key():
    assert get_text({"TOTAL": {"bbox": [1, 2, 3, 4], "text": "x"}}, "TOTAL") == "x"


def test_get_text_missing_key_gives_none():
    assert get_text({}, "TOTAL") is None


def test_build_record_full_invoice():
    data = {
        "NUMBER": {"text": "INVOICE ID INV123"},
        "DATE": {"text": "Date: 29-Mar-2015"},
        "DUE_DATE": {"text": "Due Date : 16-Aug-2016"},
        "SUB_TOTAL": {"text": "SUB_TOTAL : 475.65 $"},
        "TOTAL": {"text": "TAX INVOICE TOTAL : 496.64 $"},
    }
    record, problems = build_record(data)
    assert record["invoice_number"] == "INV123"
    assert record["invoice_date"] == "2015-03-29"
    assert record["due_date"] == "2016-08-16"
    assert record["subtotal"] == 475.65
    assert record["tax"] is None
    assert record["total"] == 496.64
    assert record["currency"] == "USD"
    assert problems == []


def test_build_record_currency_mismatch():
    data = {
        "SUB_TOTAL": {"text": "SUB_TOTAL : 10.00 EUR"},
        "TOTAL": {"text": "TOTAL : 12.00 $"},
    }
    record, problems = build_record(data)
    assert "CURRENCY_MISMATCH" in problems
    assert record["currency"] == "EUR"


def test_build_record_unreadable_amount_is_a_problem():
    record, problems = build_record({"TOTAL": {"text": "TOTAL : abc"}})
    assert record["total"] is None
    assert problems == ["TOTAL"]


def test_build_record_empty_annotation():
    record, problems = build_record({})
    assert record["total"] is None
    assert record["currency"] is None
    assert problems == []
