from pathlib import Path

from common.tables import fill


def test_writeup_tables_match_result_files():
    s = Path("WRITEUP.md").read_text()
    assert "<!-- headline -->" in s and "<!-- headline-final -->" in s and fill(s) == s
