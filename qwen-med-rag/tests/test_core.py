"""Fast CPU-only tests for the pure-Python parts (no model download needed).

    pytest -q
"""

import pytest

from medllm.prompts import LETTERS, build_target, format_question
from medllm.rag.corpus import chunk_text, iter_docs_dir
from medllm.stats import accuracy_ci95, mcnemar


def test_format_question_lists_all_options():
    q = format_question("Which drug?", ["a", "b", "c", "d"])
    for L, o in zip(LETTERS, "abcd"):
        assert f"{L}. {o}" in q
    assert "Answer: <letter>" in q


def test_build_target():
    assert build_target("B", "") == "Answer: B"
    assert build_target("C", " because ") == "Answer: C\nExplanation: because"


def test_chunk_text_overlap_and_coverage():
    words = [f"w{i}" for i in range(600)]
    chunks = chunk_text(" ".join(words), chunk_words=250, overlap=50)
    assert [len(c.split()) for c in chunks] == [250, 250, 200]
    assert chunks[1].split()[0] == "w200"          # 50-word overlap
    assert chunks[-1].split()[-1] == "w599"        # nothing lost at the end


def test_chunk_text_short_and_empty():
    assert chunk_text("") == []
    assert chunk_text("one two three") == ["one two three"]
    with pytest.raises(ValueError):
        chunk_text("x", chunk_words=10, overlap=10)


def test_iter_docs_dir(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("alpha " * 300)
    (tmp_path / "sub" / "b.md").write_text("beta " * 30)
    (tmp_path / "ignore.docx").write_text("x")
    docs = list(iter_docs_dir(tmp_path, chunk_words=250, overlap=50))
    titles = [d["title"] for d in docs]
    assert "a.txt (part 1)" in titles and "a.txt (part 2)" in titles
    assert any(t.startswith("sub/b.md") for t in titles)
    assert not any("docx" in t for t in titles)


def test_mcnemar_matches_previous_run():
    # reconstructs the MedQA result of job-129: 101 fixed, 73 broken
    gold = ["A"] * 174
    a = ["B"] * 101 + ["A"] * 73
    b = ["A"] * 101 + ["B"] * 73
    m = mcnemar(a, b, gold)
    assert (m["fixed"], m["broken"]) == (101, 73)
    assert 0.035 < m["p_value"] < 0.045


def test_mcnemar_no_difference():
    assert mcnemar(["A"], ["A"], ["A"])["p_value"] == 1.0


def test_accuracy_ci95():
    assert accuracy_ci95(0.5, 0) == 0.0
    assert abs(accuracy_ci95(0.6127, 1273) - 0.02676) < 1e-3
