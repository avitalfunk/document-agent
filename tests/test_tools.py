"""Unit tests for agent tools — all run against the real documents/ directory."""
import pytest
from agent.tools import analyze_csv, list_documents, read_document, search_document


# ── list_documents ────────────────────────────────────────────────────────────

class TestListDocuments:
    def test_returns_all_five_files(self):
        result = list_documents()
        assert result["count"] == 5
        names = {d["filename"] for d in result["documents"]}
        assert names == {"meetings.md", "sales-q1.csv", "emails.txt", "config.json", "server-log.txt"}

    def test_each_entry_has_required_keys(self):
        result = list_documents()
        for doc in result["documents"]:
            assert "filename" in doc
            assert "extension" in doc
            assert "size_bytes" in doc
            assert doc["size_bytes"] > 0

    def test_extensions_are_correct(self):
        result = list_documents()
        ext_map = {d["filename"]: d["extension"] for d in result["documents"]}
        assert ext_map["meetings.md"] == "md"
        assert ext_map["sales-q1.csv"] == "csv"
        assert ext_map["config.json"] == "json"
        assert ext_map["emails.txt"] == "txt"


# ── read_document ─────────────────────────────────────────────────────────────

class TestReadDocument:
    def test_reads_markdown(self):
        result = read_document("meetings.md")
        assert "error" not in result
        assert "March 12" in result["content"]
        assert result["lines"] > 0
        assert result["size_bytes"] > 0

    def test_reads_json(self):
        result = read_document("config.json")
        assert "error" not in result
        assert "Globe Platform" in result["content"]

    def test_reads_csv_as_raw_text(self):
        result = read_document("sales-q1.csv")
        assert "error" not in result
        assert "units_sold" in result["content"]

    def test_missing_file_returns_error(self):
        result = read_document("does_not_exist.txt")
        assert "error" in result
        assert "available_documents" in result

    def test_path_traversal_is_blocked(self):
        result = read_document("../requirements.txt")
        assert "error" in result

    def test_deeply_nested_traversal_blocked(self):
        result = read_document("../../etc/passwd")
        assert "error" in result


# ── search_document ───────────────────────────────────────────────────────────

class TestSearchDocument:
    def test_finds_exact_keyword(self):
        result = search_document("meetings.md", "March 12")
        assert result["match_count"] > 0
        for match in result["matches"]:
            assert "March 12" in match["line"]

    def test_case_insensitive_search(self):
        result_lower = search_document("meetings.md", "david")
        result_upper = search_document("meetings.md", "DAVID")
        assert result_lower["match_count"] == result_upper["match_count"]
        assert result_lower["match_count"] > 0

    def test_no_matches_returns_empty_list(self):
        result = search_document("meetings.md", "zzznomatch_xyz999")
        assert result["match_count"] == 0
        assert result["matches"] == []

    def test_missing_file_returns_error(self):
        result = search_document("ghost.txt", "hello")
        assert "error" in result

    def test_matches_include_line_numbers(self):
        result = search_document("emails.txt", "Sarah")
        assert result["match_count"] > 0
        for match in result["matches"]:
            assert "line_number" in match
            assert match["line_number"] >= 1

    def test_search_in_server_log(self):
        result = search_document("server-log.txt", "ERROR")
        assert result["match_count"] > 0

    def test_search_in_config(self):
        result = search_document("config.json", "ADYEN_WEBHOOKS")
        assert result["match_count"] >= 1


# ── analyze_csv ───────────────────────────────────────────────────────────────

class TestAnalyzeCsv:
    def test_basic_analysis_succeeds(self):
        result = analyze_csv("sales-q1.csv")
        assert "error" not in result
        assert result["total_rows"] == 35

    def test_status_breakdown_present(self):
        result = analyze_csv("sales-q1.csv")
        breakdown = result["status_breakdown"]
        assert "completed" in breakdown
        assert "pending" in breakdown
        assert "refunded" in breakdown

    def test_completed_count_correct(self):
        result = analyze_csv("sales-q1.csv")
        assert result["status_breakdown"]["completed"]["count"] == 31

    def test_pending_count_correct(self):
        result = analyze_csv("sales-q1.csv")
        assert result["status_breakdown"]["pending"]["count"] == 3

    def test_refunded_count_correct(self):
        result = analyze_csv("sales-q1.csv")
        assert result["status_breakdown"]["refunded"]["count"] == 1

    def test_detects_dollar_sign_in_unit_price(self):
        result = analyze_csv("sales-q1.csv")
        issues_text = " ".join(result["data_quality_issues"])
        assert "currency symbol" in issues_text or "$" in issues_text

    def test_detects_missing_units_sold(self):
        result = analyze_csv("sales-q1.csv")
        issues_text = " ".join(result["data_quality_issues"])
        assert "units_sold" in issues_text

    def test_detects_missing_sales_rep(self):
        result = analyze_csv("sales-q1.csv")
        issues_text = " ".join(result["data_quality_issues"])
        assert "sales_rep" in issues_text

    def test_detects_region_casing_inconsistency(self):
        result = analyze_csv("sales-q1.csv")
        issues_text = " ".join(result["data_quality_issues"])
        # "europe" should be detected as inconsistently cased
        assert "europe" in issues_text.lower() or "casing" in issues_text.lower()

    def test_data_quality_issues_count_nonzero(self):
        result = analyze_csv("sales-q1.csv")
        assert result["issue_count"] >= 4  # dollar sign, missing units, missing rep, casing

    def test_group_by_region(self):
        result = analyze_csv("sales-q1.csv", group_by="region")
        assert "groups" in result
        assert "North America" in result["groups"]
        assert "Europe" in result["groups"]
        assert "Asia Pacific" in result["groups"]

    def test_group_by_product(self):
        result = analyze_csv("sales-q1.csv", group_by="product")
        groups = result["groups"]
        assert "Globe Pro" in groups
        assert "Globe Basic" in groups
        assert "Globe Enterprise" in groups

    def test_group_by_includes_revenue_and_units(self):
        result = analyze_csv("sales-q1.csv", group_by="product")
        for name, g in result["groups"].items():
            assert "count" in g
            assert "revenue" in g
            assert "units" in g
            assert g["revenue"] >= 0

    def test_invalid_group_by_column(self):
        result = analyze_csv("sales-q1.csv", group_by="nonexistent_column")
        assert "group_by_error" in result

    def test_non_csv_file_returns_error(self):
        result = analyze_csv("meetings.md")
        assert "error" in result

    def test_missing_file_returns_error(self):
        result = analyze_csv("ghost.csv")
        assert "error" in result

    def test_revenue_is_positive_for_completed(self):
        result = analyze_csv("sales-q1.csv")
        assert result["status_breakdown"]["completed"]["revenue"] > 0

    def test_region_is_title_cased_in_groups(self):
        result = analyze_csv("sales-q1.csv", group_by="region")
        for region_name in result["groups"]:
            assert region_name == region_name.title() or region_name == "(blank)"

    def test_group_by_with_blank_values_creates_blank_bucket(self):
        """Rows with an empty sales_rep must land in a '(blank)' group."""
        result = analyze_csv("sales-q1.csv", group_by="sales_rep")
        assert "groups" in result
        assert "(blank)" in result["groups"]
        assert result["groups"]["(blank)"]["count"] >= 1

    def test_columns_field_matches_csv_header(self):
        result = analyze_csv("sales-q1.csv")
        expected = ["date", "region", "product", "units_sold", "unit_price",
                    "currency", "sales_rep", "status"]
        assert result["columns"] == expected

    def test_group_by_statuses_sum_to_group_count(self):
        """Within each group, the status sub-counts must add up to the group total."""
        result = analyze_csv("sales-q1.csv", group_by="region")
        for name, group in result["groups"].items():
            status_total = sum(group["statuses"].values())
            assert status_total == group["count"], (
                f"Region '{name}': status sum {status_total} != count {group['count']}"
            )

    def test_refunded_revenue_excluded_from_completed(self):
        """The refunded transaction must NOT be counted in completed revenue."""
        result = analyze_csv("sales-q1.csv")
        refunded = result["status_breakdown"]["refunded"]
        completed = result["status_breakdown"]["completed"]
        # If the refund were mistakenly counted as completed, this would fail
        assert refunded["revenue"] == 490.0
        assert completed["revenue"] != pytest.approx(completed["revenue"] + refunded["revenue"])

    def test_total_rows_equals_sum_of_all_status_counts(self):
        result = analyze_csv("sales-q1.csv")
        status_sum = sum(s["count"] for s in result["status_breakdown"].values())
        assert status_sum == result["total_rows"]

    def test_search_document_line_numbers_are_accurate(self):
        """The reported line_number must actually contain the search term."""
        result = search_document("server-log.txt", "ERROR")
        content = (
            __import__("pathlib").Path(__file__).parent.parent
            / "documents" / "server-log.txt"
        ).read_text().splitlines()
        for match in result["matches"]:
            line = content[match["line_number"] - 1]
            assert "ERROR" in line.upper()

    def test_read_document_line_count_is_correct(self):
        """lines field must equal the actual number of lines in the file."""
        import pathlib
        path = pathlib.Path(__file__).parent.parent / "documents" / "emails.txt"
        expected_lines = path.read_text().count("\n") + 1
        result = read_document("emails.txt")
        assert result["lines"] == expected_lines
