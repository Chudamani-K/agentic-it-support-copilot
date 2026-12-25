from copilot.ingestion.chunking import chunk_blocks
from copilot.schemas import Block

count = lambda t: len(t.split())  # whitespace tokens are enough to test the algorithm


def H(text, level=1, page=1):
    return Block("heading", text, page=page, level=level)


def P(text, page=1):
    return Block("paragraph", text, page=page)


def steps(n, page=1, words=8):
    return [Block("list_item", f"{i}. " + " ".join(f"w{i}x{j}" for j in range(words)), page=page, ordered=True)
            for i in range(1, n + 1)]


def run(blocks, size=60, overlap=10, min_tokens=5, name="Doc"):
    return chunk_blocks(blocks, name, count, size, overlap, min_tokens)


def test_every_chunk_starts_with_document_and_section_path():
    chunks = run([H("VPN"), H("Windows", 2), P("Open the client and connect.")])
    assert chunks[0].text.startswith("Doc › VPN › Windows\n")
    assert chunks[0].section_title == "VPN › Windows"


def test_heading_stack_pops_to_siblings():
    chunks = run([H("A"), H("A1", 2), P("one"), H("A2", 2), P("two"), H("B"), P("three")])
    assert [c.section_title for c in chunks] == ["A › A1", "A › A2", "B"]


def test_document_without_headings_uses_only_document_name():
    chunks = run([P("just text here")])
    assert chunks[0].text.startswith("Doc\n") and chunks[0].section_title == ""


def test_chunks_respect_size_limit_and_keep_content():
    sentences = [f"Sentence number {i} talks about topic {i} in some detail." for i in range(60)]
    chunks = run([H("Long"), P(" ".join(sentences))], size=50, overlap=8)
    assert len(chunks) > 3
    assert all(c.token_count <= 50 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(f"Sentence number {i} " in joined for i in range(60))


def test_overlap_repeats_trailing_sentences():
    sentences = [f"Alpha{i} beta{i} gamma{i}." for i in range(30)]
    chunks = run([P(" ".join(sentences))], size=30, overlap=8)
    for prev, nxt in zip(chunks, chunks[1:]):
        last_sentence = prev.text.split("\n", 1)[1].split(". ")[-1].strip()
        assert last_sentence.split()[0] in nxt.text  # the tail of one chunk reappears in the next


def test_numbered_procedure_that_fits_is_never_split():
    chunks = run([H("Steps"), P("Intro line."), *steps(5)], size=80)
    body = [c for c in chunks if "1. w1x0" in c.text]
    assert len(body) == 1
    for i in range(1, 6):
        assert f"{i}. w{i}x0" in body[0].text


def test_oversize_procedure_splits_only_at_step_boundaries_and_keeps_context_header():
    chunks = run([H("Steps"), *steps(30)], size=60, overlap=10)
    assert len(chunks) > 2
    for c in chunks:
        assert c.text.startswith("Doc › Steps\n")
        for line in c.text.split("\n")[1:]:
            assert line.split(" ")[0].rstrip(".").isdigit() and line.endswith(f"x7")  # whole steps only
    seen = {int(line.split(".")[0]) for c in chunks for line in c.text.split("\n")[1:]}
    assert seen == set(range(1, 31))


def test_small_table_stays_whole():
    rows = [["Code", "Meaning"], ["GC-4001", "Auth failed"], ["GC-4012", "MFA timeout"]]
    chunks = run([H("Errors"), Block("table", page=1, rows=rows)])
    assert len(chunks) == 1 and "Code | Meaning\nGC-4001 | Auth failed\nGC-4012 | MFA timeout" in chunks[0].text


def test_large_table_splits_by_rows_and_repeats_header_row():
    rows = [["Code", "Meaning"]] + [[f"E{i}", "some description text"] for i in range(40)]
    chunks = run([H("Errors"), Block("table", page=2, rows=rows)], size=40, overlap=5)
    assert len(chunks) > 2
    for c in chunks:
        assert "Code | Meaning" in c.text and c.token_count <= 40
    found = {f"E{i}" for i in range(40) if any(f"E{i} |" in c.text for c in chunks)}
    assert len(found) == 40


def test_page_number_is_first_page_of_chunk_content():
    chunks = run([H("S"), P("first page text", page=3)])
    assert chunks[0].page_number == 3
    assert run([P("no page", page=None)])[0].page_number is None


def test_tiny_trailing_chunk_is_merged_when_it_fits():
    long_para = " ".join(f"Word{i} is here." for i in range(14))   # 42 tokens
    chunks = run([P(long_para), P("tail")], size=50, overlap=6, min_tokens=12)
    assert len(chunks) == 1 and "tail" in chunks[0].text


def test_single_giant_word_is_still_split():
    giant = "A" * 500
    chunks = chunk_blocks([P(giant)], "Doc", lambda t: max(1, len(t) // 10) if " " not in t else len(t.split()),
                          chunk_size=30, overlap=4, min_chunk_tokens=1)
    assert len(chunks) > 1
    assert "".join(c.text.split("\n", 1)[1] for c in chunks).replace("\n", "") .count("A") >= 500


def test_deterministic():
    blocks = [H("A"), P(" ".join(f"Sentence {i} ends here." for i in range(40))), *steps(12)]
    first = [c.text for c in run(blocks, size=40)]
    second = [c.text for c in run(blocks, size=40)]
    assert first == second


def test_overlap_must_be_smaller_than_half_chunk():
    import pytest
    with pytest.raises(ValueError):
        run([P("x")], size=40, overlap=20)


def test_chunk_indexes_are_sequential_across_sections():
    chunks = run([H("A"), P("one"), H("B"), P("two"), H("C"), P("three")])
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
