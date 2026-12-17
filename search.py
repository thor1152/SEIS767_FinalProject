"""MiniLM sentence embeddings and a local search index."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ingestion import read_manuals

STOP_WORDS = set("""
a an and are at can do does for from has how i in is it its me model my of on or
please tell that the this to tool what when where which with would you your
should could need much many about use
""".split())

ALIASES = {
    "volts": "voltage", "volt": "voltage", "weigh": "weight", "weighs": "weight",
    "speeds": "speed", "brushes": "brush", "cleaning": "clean", "blades": "blade",
    "batteries": "battery", "replacing": "replace", "replacement": "replace",
}


def keywords(text):
    words = re.findall(r"[a-z]+", text.lower())
    return {ALIASES.get(word, word) for word in words} - STOP_WORDS


def has_evidence(query, text, score):
    # Similar topics alone are weak evidence for an exact specification.
    terms = keywords(query)
    overlap = terms & keywords(text)
    if not overlap or ("|" not in text and len(text.split()) < 4):
        return False
    cleaning = terms <= {"how", "clean"} and "clean" in overlap
    if score < 0.45 and len(overlap) < 2 and not cleaning and not ("|" in text and (terms == overlap or "voltage" in overlap)):
        return False
    required = terms & {"brush", "brake", "clean", "replace"}
    if not required.issubset(overlap):
        return False
    if "blade" in terms and terms & {"size", "diameter"}:
        return "diameter" in keywords(text) and bool(re.search(r"\d", text))
    if "torque" in terms and terms & {"max", "maximum", "peak"}:
        return bool(re.search(r"\bn[·. ]?m\b|\b(?:in|ft)[ .-]?lbs?\b", text, re.I))
    if ("how long" in query.lower() or "time" in terms) and terms & {"charge", "charging"}:
        return bool(re.search(r"\b(minutes?|hours?)\b", text, re.I))
    if "how long" in query.lower():
        return bool(re.search(r"\b(seconds?|minutes?|hours?|days?|months?|years?)\b", text, re.I))
    if "voltage" in terms:
        if "total length of cord" in text.lower() or "minimum gauge" in text.lower():
            return False
        if "nominal" in terms and "nominal" not in overlap:
            return False
        if not (terms & {"input", "output"}).issubset(overlap):
            return False
        return bool(re.search(r"\d\s*v(olts?)?\b|volts\s*\|\s*\d", text, re.I))
    if "ah" in terms:
        return bool(re.search(r"\d\s*ah\b", text, re.I))
    return True


def load_encoder():
    tokenizer = Tokenizer.from_file("models/minilm/tokenizer.json")
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession("models/minilm/model.onnx", options)
    return tokenizer, session


def embed(texts, encoder):
    tokenizer, session = encoder
    batches = []
    for start in range(0, len(texts), 32):
        tokens = tokenizer.encode_batch(texts[start:start + 32])
        mask = np.array([item.attention_mask for item in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.array([item.ids for item in tokens], dtype=np.int64),
            "token_type_ids": np.array([item.type_ids for item in tokens], dtype=np.int64),
            "attention_mask": mask,
        }
        # Average real tokens only, then normalize for cosine similarity.
        hidden = session.run(None, inputs)[0]
        vectors = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        batches.append(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    return np.vstack(batches)


def index_signature(catalog):
    # Reuse the embeddings across restarts until a PDF, the catalog or the encoder changes.
    digest = hashlib.sha256(json.dumps(catalog).encode())
    paths = [Path(__file__), Path(__file__).with_name("ingestion.py"),
             Path("models/minilm/model.onnx"), Path("models/minilm/tokenizer.json")]
    for path in paths + [Path("manuals") / name for name in catalog]:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_index(catalog):
    encoder = load_encoder()
    cache = Path("manual-index.npz")
    signature = index_signature(catalog)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved["signature"].item() == signature:
                return json.loads(saved["passages"].item()), saved["vectors"], encoder

    passages = read_manuals(catalog)
    if not passages:
        return [], None, encoder
    vectors = embed([p["text"] for p in passages], encoder).astype(np.float32)
    temp = cache.with_suffix(".tmp.npz")
    np.savez(temp, signature=signature, passages=json.dumps(passages).encode(), vectors=vectors)
    temp.replace(cache)
    return passages, vectors, encoder


def normalize_codes(question, models):
    # Allow DWE 575 and DWE-575, but keep every digit and variant suffix.
    text = re.sub("[‐‑–—]", "-", question.upper())
    for prefix in {re.match(r"[A-Z]+", m).group() for m in models if m[0].isalpha()}:
        text = re.sub(rf"\b{prefix}[- ]+(?=\d)", prefix, text)
    return text


def model_codes(question, models):
    text = normalize_codes(question, models)
    codes = set(re.findall(r"\b(?:[A-Z]+-?\d+[A-Z0-9-]*|\d{4}-\d{2}|\d{2}-\d{2}-\d{4}[A-Z]?)\b", text))
    # M12 and M18 identify a battery platform, not a second tool model.
    return codes - {"M12", "M18"}


def search(question, index, limit=3, manufacturer=None, tool=None):
    passages, vectors, encoder = index
    models = {m for p in passages for m in p["models"]}
    codes = model_codes(question, models)
    if tool and not codes:
        codes = {tool["model"]}
    if len(codes) != 1 or not codes.issubset(models):
        return []
    model = codes.pop()
    brands = {p["manufacturer"] for p in passages if p["manufacturer"].lower() in question.lower()}

    # Search for the requested fact without the model name.
    query = normalize_codes(question, models).replace(model, "")
    query = re.sub(r"\bM(?:12|18)\b", "", query)
    for brand in brands:
        query = query.replace(brand.upper(), "")
    if tool:
        # Once the user identifies the tool, retrieve the requested fact.
        query = re.sub(r"\bHIGH[- ]TORQUE(?=\s+IMPACT)", "", query)
        identity = set(re.findall(r"[A-Z]+", tool["name"].upper())) & {
            "DRILL", "DRIVER", "IMPACT", "WRENCH", "RATCHET", "HAMMER", "FUEL",
            "CORDLESS", "CORDED", "CIRCULAR", "CHAIN", "SAW", "GRINDER", "MOWER",
            "BLOWER", "TRIMMER", "AUGER", "ROUTER", "POLISHER", "COMPRESSOR",
            "LED", "WORK", "LIGHT", "LXT", "CXT",
        }
        for word in identity:
            query = re.sub(rf"\b{word}\b", "", query)
        query = re.sub(r"\bHALF[- ]INCH\b", "", query)
        query = re.sub(r'\d+/\d+[- ]*(?:INCH(?:ES)?)?["″]?', "", query)
    query = " ".join(query.split())
    if query.rstrip(" ?") in {"HOW LONG IS", "HOW LONG IS THE", "HOW LONG IS THE DRILL"}:
        query = "overall length"
    # Give each requested specification a chance to retrieve its own table row.
    parts = [part for part in re.split(r"\bAND\b", query) if keywords(part)]
    if not parts:
        return []
    matches = {}
    for part, vector in zip(parts, embed(parts, encoder)):
        terms = keywords(part)
        similarities = vectors @ vector
        for i, passage in enumerate(passages):
            if manufacturer and passage["manufacturer"] != manufacturer:
                continue
            if model not in passage["models"] or (brands and brands != {passage["manufacturer"]}):
                continue
            similarity = float(similarities[i])
            if tool and "clean" in terms and "charger" not in terms and "charger" in passage["text"].lower():
                continue
            if similarity < 0.25 or not has_evidence(part, passage["text"], similarity):
                continue
            text = passage["text"]
            overlap = len(terms & keywords(text)) / len(terms)
            score = 0.7 * similarity + 0.3 * overlap
            match = matches.setdefault(i, {
                **passage, "score": 0, "parts": set(), "part_count": len(parts),
                "exact_row": False,
            })
            match["parts"].add(part)
            if "|" in text and terms.issubset(keywords(text.split("|")[0])):
                match["exact_row"] = True
            if score > match["score"]:
                match.update(score=score, similarity=round(similarity, 4), all_terms=overlap == 1)

    # Reserve a place for each question part before filling remaining slots.
    ranked = sorted(matches.values(), key=lambda p: (p["exact_row"], p["score"]), reverse=True)
    # Revisions often repeat the same paragraphs word for word.
    unique = {}
    for match in ranked:
        unique.setdefault(match["text"], match)
    ranked = list(unique.values())
    chosen = []
    for part in parts:
        for match in ranked:
            if part in match["parts"]:
                if match not in chosen:
                    chosen.append(match)
                break
    chosen.extend(p for p in ranked if p not in chosen)
    return chosen[:limit]
