"""Read PDFs one page at a time so every passage has a real citation."""

import re
from pathlib import Path

import pymupdf


def chunk_text(text):
    # Rejoin words split across PDF lines. Keep sentences together when possible.
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    text = " ".join(text.replace("\x07", "").split())
    chunk = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
        words = sentence.split()
        if chunk and len(chunk) + len(words) > 80:
            yield " ".join(chunk)
            chunk = []
        while len(words) > 80:
            yield " ".join(words[:80])
            words = words[80:]
        chunk.extend(words)
    if chunk:
        yield " ".join(chunk)


def table_rows(table, models):
    # A blank first cell continues the previous heading (e.g. High and Low RPM).
    rows = table.extract()
    if len(rows) == 2 and "Max" in str(rows[0][0]) and "Battery Packs" in str(rows[0][1]):
        # This table lists a battery family and the chargers that work with it.
        packs = re.findall(r"\bDCBP?\d+\w*", rows[0][1])
        chargers = re.findall(r"\bDCB\d+\w*", rows[1][1])
        yield f"Maximum battery voltage | {rows[0][0]}", packs
        yield f"{rows[0][0]} battery packs | {', '.join(packs)} | Chargers | {', '.join(chargers)}", packs + chargers
        return
    columns = {i: cell for i, cell in enumerate(rows[0]) if cell in models}
    group = []
    for row in rows:
        if row[0] and group:
            yield "\n".join(group), models
            group = []
        # Separate side-by-side model values. Merged cells apply to both models.
        if len(columns) > 1 and all(row[i] for i in columns):
            for i, model in columns.items():
                cells = [*row[:min(columns)], row[i]]
                yield " | ".join(" ".join(c.split()) for c in cells if c), [model]
            continue
        group.append(" | ".join(" ".join(cell.split()) for cell in row if cell))
    if group:
        yield "\n".join(group), models


def specification_rows(text, models):
    # Milwaukee uses dotted lines and "Cat. No." headings instead of a grid.
    active = models
    for line in text.splitlines():
        cells = re.split(r"\.{3,}", line, maxsplit=1)
        if len(cells) != 2:
            continue
        label, value = (cell.strip(" .…\t") for cell in cells)
        if label.startswith("Cat. No"):
            active = [value] if value in models else models
            continue
        if "Temperature" in label or "Battery Packs" in label:
            active = models
        specific = [model for model in models if model in label]
        if label and value:
            yield f"{label} | {value}", specific or active


def read_page(page, info):
    number = page.number + 1
    if number == 1 and info["manufacturer"] == "DeWalt":
        # Some cordless manuals put the Max* rating only in the cover title.
        cover = " ".join(page.get_text().split())
        for model in info["models"]:
            rating = re.search(rf"\b{model}\b.{{0,32}}?(\d+\s*V Max\*)", cover)
            if rating:
                yield f"Maximum voltage | {rating[1]}", [model]
    tables = []
    if number in info.get("table_pages", []):
        tables = page.find_tables().tables
        for table in tables:
            yield from table_rows(table, info["models"])

    specifications = []
    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text, _, kind = block
        center = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if kind != 0 or any(center in pymupdf.Rect(t.bbox) for t in tables):
            continue
        if number in info.get("spec_pages", []) and "..." in text:
            before, heading, after = text.partition("SPECIFICATIONS\n")
            specifications.append(after if heading else text)
            if not heading:
                continue
            text = before

        # Some sections of a shared manual only apply to one variant.
        models = info["models"]
        for area in info.get("model_areas", []):
            if number == area["page"] and center in pymupdf.Rect(area["box"]):
                models = area["models"]

        for chunk in chunk_text(text):
            if any(phrase in chunk for phrase in info.get("exclude_text", [])):
                continue
            if len(chunk) >= 12 and (len(chunk.split()) >= 8 or re.search(r"[.!?\d]", chunk)):
                codes = set(re.findall(r"\b[A-Z]+\d+[A-Z0-9]*\b|\b\d{2,4}-\d{2}(?:-\d{4}R?)?\b", chunk))
                mentioned = [model for model in models if model in codes]
                yield chunk, mentioned or models

    if specifications:
        text = "\n".join(specifications)
        text = re.sub(r"\n\s*(\d+(?:\.\d+)? DC)\s*\n", r" / \1\n", text)
        yield from specification_rows(text, info["models"])


def read_manuals(catalog):
    passages = []
    for filename, info in catalog.items():
        with pymupdf.open(Path("manuals") / filename) as pdf:
            for number in info.get("pages", range(1, len(pdf) + 1)):
                for text, models in read_page(pdf[number - 1], info):
                    passages.append({
                        "file": filename, "page": number, "text": text,
                        "manufacturer": info["manufacturer"], "models": models,
                    })
    return passages
