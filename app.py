"""Streamlit chat for comparing two ways to answer the same question."""

import csv
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import pymupdf
import streamlit as st

from agents import REVIEW, baseline_agent, rag_agent
from search import build_index
from tool_lookup import description_only, load_tools, resolve_tool, tool_label


@st.cache_resource(show_spinner="Reading and embedding the manuals…")
def load_manuals(catalog):
    return build_index(catalog)


def log_results(results):
    path = Path("logs/timings.csv")
    path.parent.mkdir(exist_ok=True)
    timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow([
                "timestamp", "agent", "total_s", "retrieval_s", "model_s",
                "prompt_ms", "generation_ms", "input_tokens", "output_tokens", "total_tokens",
                "human_review", "withheld", "file", "pdf_page", "cosine_similarity",
            ])
        for result in results:
            source = result["source"] or {}
            writer.writerow([
                timestamp, result["agent"], result["total_s"], result["retrieval_s"],
                result["model_s"], result.get("prompt_ms"), result.get("generation_ms"),
                result["input_tokens"], result["output_tokens"],
                result["total_tokens"], result.get("support") in {"NONE", "RELATED"} or result.get("summary_needs_review", False),
                False, source.get("file"),  # Keep the old CSV's withheld column.
                source.get("page"), source.get("similarity"),
            ])


@st.dialog("Manual page", width="large")
def show_page(source):
    st.caption(f"{source['file']} · PDF page {source['page']}")
    with pymupdf.open(Path("manuals") / source["file"]) as pdf:
        page = pdf[source["page"] - 1]
        st.image(page.get_pixmap(dpi=160).tobytes("png"), width="stretch")


def show_passage(source, turn, position):
    st.text(source["text"])
    st.caption(f"[{position + 1}] {source['manufacturer']} · {source['file']} · PDF page {source['page']} "
               f"· Cosine similarity {source['similarity']:.3f}")
    if st.button("View PDF page", key=f"page-{turn}-{position}"):
        show_page(source)


def lookup_manual(question, index, tools, manufacturer, selected=None, tool_name=None):
    started = perf_counter()
    candidates = resolve_tool(question, tools, manufacturer, selected, tool_name)
    identified = len(candidates) == 1 and description_only(question, candidates[0])
    if len(candidates) != 1 or identified:
        return {
            "agent": "RAG-enabled agent", "source": None, "sources": [], "summary": "",
            "answer": "", "support": "IDENTIFIED" if identified else "CHOOSE" if candidates else "NONE",
            "tool": candidates[0] if identified else None,
            "candidates": [] if identified else candidates, "manufacturer_filter": manufacturer,
            "reason": "Tool identified. Choose it in the sidebar for follow-up questions." if identified else
            "Choose the tool that matches yours." if candidates else
            "I couldn't match a tool in the loaded manuals. Try a description such as M12 drill, choose a tool in the sidebar, or check the manufacturer filter.",
            "retrieval_s": round(perf_counter() - started, 4),
            "total_s": round(perf_counter() - started, 4), "model_s": 0,
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
        }
    tool = candidates[0]
    identification_s = perf_counter() - started
    result = rag_agent(question, index, manufacturer=manufacturer, tool=tool)
    result["tool"] = tool
    result["retrieval_s"] = round(result["retrieval_s"] + identification_s, 4)
    result["total_s"] = round(perf_counter() - started, 4)
    return result


def choose_manual(turn, index, tools):
    question, results = st.session_state.history[turn]
    old = results[1]
    selected = st.session_state[f"tool-choice-{turn}"]
    result = lookup_manual(question, index, tools, old["manufacturer_filter"], selected)
    results[1] = result
    tool = next(t for t in tools if t["model"] == selected)
    st.session_state.manufacturer_choice = tool["manufacturer"]
    st.session_state.tool_name_choice = tool["name"]
    st.session_state.selected_tool = selected
    log_results([result])


def show_answer(result, turn, index, tools):
    st.subheader(result["agent"])
    source = result["source"]
    if result.get("tool"):
        st.caption("Manual for " + tool_label(result["tool"]))
    if result["agent"] == "Baseline agent":
        st.caption("Training only · Unverified")
        st.markdown(result["answer"])
    elif result.get("support") == "IDENTIFIED":
        st.success(result["reason"])
    elif result.get("candidates"):
        st.info(result["reason"])
        options = {t["model"]: t for t in result["candidates"]}
        chosen = st.selectbox("Matching tools", list(options), index=None,
                              format_func=lambda code: tool_label(options[code]),
                              placeholder="Choose your tool", key=f"tool-choice-{turn}")
        st.button("Use this manual", key=f"use-tool-{turn}", disabled=chosen is None,
                  on_click=choose_manual, args=(turn, index, tools))
    elif not source:
        st.warning(result.get("reason", REVIEW))
    else:
        summary = result.get("summary")
        if summary:
            st.markdown("**Qwen summary**")
            st.markdown(summary)
            references = ", ".join(f"[{i}]" for i in range(1, len(result["sources"]) + 1))
            st.caption("Based on manual excerpts " + references)
        elif result.get("summary_needs_review"):
            st.warning("The generated summary needs human review. Check the manual excerpts below.")
        if result.get("support") == "RELATED":
            st.info("Related passage only. Qwen could not confirm an answer. Check the page for context.")
        elif result.get("support") == "PARTIAL":
            st.caption("Partial answer · The manual excerpts leave some details unresolved.")
        if summary or result.get("summary_needs_review"):
            st.markdown("**Manual excerpts**")
        for position, passage in enumerate(result.get("sources", [source])):
            if position:
                st.divider()
            show_passage(passage, turn, position)

    st.divider()
    time_col, token_col = st.columns(2)
    time_col.metric("Total time", f"{result['total_s']:.2f} s")
    token_col.metric("Total tokens", result["total_tokens"])
    time_col.caption(f"Model {result['model_s']:.2f} s · Search {result['retrieval_s']:.3f} s")
    token_col.caption(f"{result['input_tokens']} input · {result['output_tokens']} output")


def turn_columns(question):
    with st.chat_message("user"):
        st.text(question)
    return st.columns(2)


def main():
    st.set_page_config(page_title="Power Tool Manuals", layout="wide")
    st.title("Power Tool Manuals")
    st.write("Compare a short Qwen2.5‑3B answer with a summary and excerpts from the manual.")
    catalog = json.loads(Path("manuals.json").read_text(encoding="utf-8"))
    index = load_manuals(catalog)
    tools = load_tools(catalog, json.loads(Path("tool_names.json").read_text(encoding="utf-8")))

    manufacturers = sorted({info["manufacturer"] for info in catalog.values()})
    with st.sidebar:
        choice = st.selectbox("Manufacturer", ["All manufacturers", *manufacturers],
                              key="manufacturer_choice")
        manufacturer = choice if choice in manufacturers else None
        choices = [t for t in tools if not manufacturer or t["manufacturer"] == manufacturer]
        names = sorted({t["name"] for t in choices})
        if st.session_state.get("tool_name_choice") not in names:
            st.session_state.tool_name_choice = None
        tool_name = st.selectbox("Tool", names, index=None, placeholder="Choose a tool",
                                 key="tool_name_choice")
        models = sorted(t["model"] for t in choices if t["name"] == tool_name)
        if st.session_state.get("selected_tool") not in models:
            st.session_state.selected_tool = None
        selected = st.selectbox("Model number (optional)", models, index=None,
                                placeholder="Choose a model if known", key="selected_tool",
                                disabled=not tool_name)
        count = sum(1 for p in index[0] if not manufacturer or p["manufacturer"] == manufacturer)
        manuals = sum(1 for info in catalog.values() if not manufacturer or info["manufacturer"] == manufacturer)
        st.caption(f"{manuals} manuals · {count:,} indexed passages")
        if st.button("Clear chat"):
            st.session_state.history = []
            for key in list(st.session_state):
                if key.startswith("tool-choice-"):
                    del st.session_state[key]
        st.divider()
        st.caption("Choose a tool, then ask your question. You can leave the model number blank.")
        st.caption("The baseline answers independently. RAG checks up to three passages "
                   "and cites the pages it uses. Each question starts a new conversation.")
        st.caption("Timings and token counts are saved to logs/timings.csv.")

    if "history" not in st.session_state:
        st.session_state.history = []
    for turn, (question, results) in enumerate(st.session_state.history):
        for column, result in zip(turn_columns(question), results):
            with column.container(border=True):
                show_answer(result, turn, index, tools)

    question = st.chat_input('Describe your tool and ask a question, e.g. what voltage is an M12 drill?')
    if question and question.strip():
        left, right = turn_columns(question)
        turn = len(st.session_state.history)
        with left.container(border=True):
            with st.spinner("Asking the baseline agent…"):
                baseline = baseline_agent(question)
            show_answer(baseline, turn, index, tools)
        with right.container(border=True):
            with st.spinner("Checking the manual…"):
                rag = lookup_manual(question, index, tools, manufacturer, selected, tool_name)
            show_answer(rag, turn, index, tools)
        results = [baseline, rag]
        log_results(results)
        st.session_state.history.append((question, results))


if __name__ == "__main__":
    main()
