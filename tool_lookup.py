"""Find a tool by its name, platform and size before searching its manual."""

import re

from search import model_codes


def load_tools(catalog, names):
    tools = {}
    for filename, info in catalog.items():
        for model in info["models"]:
            tools.setdefault(model, {
                "model": model, "manufacturer": info["manufacturer"],
                "name": names.get(model, model),
            })
    return list(tools.values())


def tool_label(tool):
    return f"{tool['manufacturer']} {tool['name']} ({tool['model']})"


def description_only(question, tool):
    known = description_words(tool_label(tool))
    filler = {"a", "an", "my", "the", "show", "find", "me", "manual", "tool",
              "high", "torque", "inch", "for", "need", "i", "hammer", "hog",
              "detent", "brushless", "corded", "cordless"}
    words = description_words(question)
    sizes = {word for word in words if "/" in word}
    return not (words - known - filler - sizes)


def description_words(text):
    text = text.lower().replace("½", "1/2").replace("¾", "3/4")
    for phrase, replacement in {
        "half inch": "1/2", "half-inch": "1/2", "chainsaw": "chain saw",
        "flashlight": "light", "worklight": "work light",
        "impact gun": "impact wrench", "rattle gun": "impact wrench",
        "hammerdrill": "hammer drill", "high-torque": "high torque",
    }.items():
        text = text.replace(phrase, replacement)
    words = set(re.findall(r"\d+/\d+|[a-z]+\d*|\d+v", text))
    aliases = {"drills": "drill", "saws": "saw", "grinders": "grinder",
               "wrenches": "wrench", "batteries": "battery", "inches": "inch"}
    return {aliases.get(word, word) for word in words}


def find_tools(description, tools, manufacturer=None):
    brands = {t["manufacturer"] for t in tools
              if t["manufacturer"].lower() in description.lower()}
    candidates = [t for t in tools if (not manufacturer or t["manufacturer"] == manufacturer)
                  and (not brands or brands == {t["manufacturer"]})]
    models = {t["model"] for t in tools}
    codes = model_codes(description, models)
    if codes:
        return [t for t in candidates if codes == {t["model"]}]

    words = description_words(description)
    families = words & {
        "drill", "driver", "impact", "wrench", "ratchet", "saw", "chain", "circular",
        "grinder", "mower", "blower", "trimmer", "auger", "router", "polisher",
        "compressor", "light", "charger", "battery", "inspection", "monitor", "reel",
        "hub", "tablet", "vibrator", "stand",
    }
    if families - {"battery", "charger"}:
        families -= {"battery", "charger"}
    platforms = words & {"m12", "m18", "lxt", "cxt", "20v", "60v"}
    sizes = {word for word in words if "/" in word}
    features = words & {"hammer", "hog", "detent", "brushless", "corded", "cordless"}
    if not (families | platforms | sizes | features):
        return []
    matches = []
    for tool in candidates:
        terms = description_words(tool["name"])
        # Keep the search in the requested family and battery platform.
        if families and not families & terms:
            continue
        if platforms and not platforms & terms:
            continue
        # Size and feature matches improve the rank without excluding alternatives.
        score = (
            4 * len(families & terms)
            + 3 * len(platforms & terms)
            + 2 * len(sizes & terms)
            + len(features & terms)
        )
        if score:
            matches.append((score, tool))
    return [tool for _, tool in sorted(matches, key=lambda item: (-item[0], tool_label(item[1])))]


def resolve_tool(question, tools, manufacturer=None, selected=None, tool_name=None):
    candidates = find_tools(question, tools, manufacturer)
    if model_codes(question, {t["model"] for t in tools}):
        return candidates
    if tool_name:
        brands = {t["manufacturer"] for t in tools
                  if t["manufacturer"].lower() in question.lower()}
        platforms = description_words(question) & {"m12", "m18", "lxt", "cxt", "20v", "60v"}
        return [t for t in tools if t["name"] == tool_name
                and (not manufacturer or t["manufacturer"] == manufacturer)
                and (not selected or t["model"] == selected)
                and (not brands or brands == {t["manufacturer"]})
                and (not platforms or platforms & description_words(t["name"]))]
    if selected:
        chosen = [t for t in tools if t["model"] == selected
                  and (not manufacturer or t["manufacturer"] == manufacturer)]
        brands = {t["manufacturer"] for t in tools
                  if t["manufacturer"].lower() in question.lower()}
        platforms = description_words(question) & {"m12", "m18", "lxt", "cxt", "20v", "60v"}
        if chosen and (not brands or brands == {chosen[0]["manufacturer"]}):
            if not platforms or platforms & description_words(chosen[0]["name"]):
                return chosen
    return candidates
