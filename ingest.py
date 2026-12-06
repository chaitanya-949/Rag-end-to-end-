"""Structure-aware ingestion: PDFs in data/raw -> data/chunks.jsonl

- Text is chunked by paragraphs inside sections (a chunk never crosses a heading).
- Tables are detected, converted to markdown, and stored as their own chunks
  together with their caption (a table is never mixed into paragraph text).

Run:  python ingest.py
Needs: pip install pymupdf
"""
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf

RAW_DIR = Path("data/raw")
OUT_FILE = Path("data/chunks.jsonl")
MAX_WORDS = 250          # max words in a text chunk
MAX_TABLE_WORDS = 400    # tables bigger than this are split by rows (header repeated)
OVERLAP_MAX_WORDS = 60   # last paragraph is repeated in the next chunk if this short
CAPTION = re.compile(r"^Table\s+\d+", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


# ---------- 1. read the PDF ----------

def clean_cell(c):
    return re.sub(r"\s+", " ", c or "").replace("|", "/").strip()


def table_to_markdown_lines(rows):
    """Rows from PyMuPDF -> markdown lines [header, separator, row, row, ...]."""
    rows = [[clean_cell(c) for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2 or len(rows[0]) < 2:
        return None  # too small to be a real table
    head = "| " + " | ".join(rows[0]) + " |"
    sep = "|" + "---|" * len(rows[0])
    return [head, sep] + ["| " + " | ".join(r) + " |" for r in rows[1:]]


def read_items(doc):
    """Return a flat, ordered list of text lines and tables (with page + y position)."""
    items = []
    for page_no, page in enumerate(doc, start=1):
        h = page.rect.height
        tables = []
        for t in page.find_tables().tables:
            lines = table_to_markdown_lines(t.extract())
            if lines:
                rect = pymupdf.Rect(t.bbox)
                tables.append(rect)
                items.append({"kind": "table", "page": page_no, "y": rect.y0, "lines": lines})

        page_items = []
        for bi, block in enumerate(page.get_text("dict")["blocks"]):
            if block.get("type") != 0:
                continue
            b = pymupdf.Rect(block["bbox"])
            if b.y1 < h * 0.05 or b.y0 > h * 0.94:
                continue  # page header / page number
            centre = pymupdf.Point((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)
            if any(r.contains(centre) for r in tables):
                continue  # this text is inside a table, already captured
            for line in block["lines"]:
                if abs(line["dir"][0] - 1) > 0.1:
                    continue  # rotated text (arXiv side stamp)
                text = "".join(s["text"] for s in line["spans"]).strip()
                if text:
                    page_items.append({
                        "kind": "line", "page": page_no, "y": line["bbox"][1],
                        "block": (page_no, bi), "text": text,
                        "size": max(s["size"] for s in line["spans"]),
                    })
        items.extend(page_items)
    items.sort(key=lambda i: (i["page"], i["y"]))  # reading order (single-column papers)
    return items


# ---------- 2. build sections ----------

def build_sections(items):
    """Return (title, sections). Each section = {name, content:[text/table entries]}."""
    line_items = [i for i in items if i["kind"] == "line"]
    sizes = Counter()
    for i in line_items:
        sizes[round(i["size"])] += len(i["text"])
    body = sizes.most_common(1)[0][0] if sizes else 10

    first_page = [i for i in line_items if i["page"] == 1]
    big = max((i["size"] for i in first_page), default=0)
    title_size = big if big >= body + 3 else None
    title = " ".join(i["text"] for i in first_page if title_size and abs(i["size"] - title_size) < 0.5)

    sections = [{"name": "Start", "content": []}]
    para, para_page, last_block, in_refs = [], 1, None, False

    def flush():
        nonlocal para
        text = re.sub(r"\s+", " ", " ".join(para)).strip()
        para = []
        if text and not in_refs and not text.isdigit():
            sections[-1]["content"].append({"kind": "text", "page": para_page, "text": text})

    for it in items:
        if it["kind"] == "table":
            flush()
            if not in_refs:
                sections[-1]["content"].append(it)
            continue
        if title_size and it["page"] == 1 and abs(it["size"] - title_size) < 0.5:
            continue  # title line
        text = it["text"]
        is_heading = it["size"] >= body + 1 and len(text.split()) <= 12 and not text.endswith(".")
        if is_heading:
            flush()
            in_refs = "reference" in text.lower() or "bibliograph" in text.lower()
            if not in_refs:
                sections.append({"name": text, "content": []})
            continue
        if it["block"] != last_block:
            flush()
            para_page = it["page"]
        last_block = it["block"]
        para.append(text)
    flush()

    for s in sections:
        attach_captions(s["content"])
    return title, [s for s in sections if s["content"]]


def attach_captions(content):
    """Move a 'Table N: ...' paragraph next to a table into that table's caption."""
    i = 0
    while i < len(content):
        if content[i]["kind"] == "table":
            content[i].setdefault("caption", "")
            for j in (i - 1, i + 1):  # caption can be above or below the table
                if 0 <= j < len(content) and content[j]["kind"] == "text" and CAPTION.match(content[j]["text"]):
                    content[i]["caption"] = content[j]["text"]
                    del content[j]
                    if j < i:
                        i -= 1
                    break
        i += 1


# ---------- 3. chunk ----------

def words(text):
    return len(text.split())


def split_long(text):
    """Split a very long paragraph on sentence boundaries into pieces <= MAX_WORDS."""
    if words(text) <= MAX_WORDS:
        return [text]
    pieces, cur = [], []
    for sent in SENTENCE.split(text):
        sent_words = sent.split()
        for k in range(0, len(sent_words), MAX_WORDS):  # run-on text with no punctuation
            part = " ".join(sent_words[k:k + MAX_WORDS])
            if cur and words(" ".join(cur + [part])) > MAX_WORDS:
                pieces.append(" ".join(cur))
                cur = []
            cur.append(part)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def chunk_section(content):
    """Return a list of (page, type, text)."""
    out, buf, buf_words, buf_page = [], [], 0, 1

    def flush(keep_overlap):
        nonlocal buf, buf_words
        if buf:
            out.append((buf_page, "text", "\n\n".join(buf)))
        if keep_overlap and buf and words(buf[-1]) <= OVERLAP_MAX_WORDS:
            buf, buf_words = [buf[-1]], words(buf[-1])
        else:
            buf, buf_words = [], 0

    for item in content:
        if item["kind"] == "table":
            flush(keep_overlap=False)
            buf = []
            head, rows = item["lines"][:2], item["lines"][2:]
            group, g_words = [], 0
            groups = []
            for r in rows:
                if group and g_words + words(r) > MAX_TABLE_WORDS:
                    groups.append(group)
                    group, g_words = [], 0
                group.append(r)
                g_words += words(r)
            groups.append(group)
            for g in groups:
                caption = item.get("caption", "")
                text = (caption + "\n\n" if caption else "") + "\n".join(head + g)
                out.append((item["page"], "table", text))
            continue
        for piece in split_long(item["text"]):
            if buf and buf_words + words(piece) > MAX_WORDS:
                flush(keep_overlap=True)
            if not buf:
                buf_page = item["page"]
            buf.append(piece)
            buf_words += words(piece)
    flush(keep_overlap=False)
    return out


# ---------- 4. run ----------

def main():
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {RAW_DIR.resolve()}")

    total = 0
    with OUT_FILE.open("w", encoding="utf-8") as out:
        for pdf in pdfs:
            paper_id = re.sub(r"v\d+$", "", pdf.stem)  # 2005.11401v4 -> 2005.11401
            doc = pymupdf.open(pdf)
            title, sections = build_sections(read_items(doc))
            title = title or paper_id

            n_text = n_table = 0
            for sec in sections:
                for page, kind, text in chunk_section(sec["content"]):
                    out.write(json.dumps({
                        "chunk_id": f"{paper_id}::{total:04d}",
                        "paper_id": paper_id,
                        "title": title,
                        "file": pdf.name,
                        "section": sec["name"],
                        "page": page,
                        "type": kind,
                        "text": text,
                    }, ensure_ascii=False) + "\n")
                    total += 1
                    n_text += kind == "text"
                    n_table += kind == "table"
            print(f"{pdf.name}: '{title[:60]}' | {len(sections)} sections | "
                  f"{n_text} text chunks | {n_table} table chunks")
    print(f"Saved {total} chunks to {OUT_FILE}")


if __name__ == "__main__":
    main()