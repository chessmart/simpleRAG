"""
Extract clean, structured recipe text from HTML.

Strategy (most reliable first):
  1. schema.org/Recipe JSON-LD   (<script type="application/ld+json">) - used by most recipe sites
  2. schema.org/Recipe microdata (itemprop="recipeIngredient", ...)
  3. HTML heuristics             (class names like "ingredient" / "instruction", else main content)

If structured data is missing ingredients or instructions (or gives ingredients as one flat
list while the page groups them), the gaps are filled from the visible HTML.

The result is a `Recipe` object (or a list of them, via extract_recipes / load_all, for pages
with several recipes) that can be rendered as:
  - recipe.to_text()     -> one Markdown-ish document (good for reading)
  - recipe.to_chunks()   -> section-level chunks under DEFAULT_MAX_TOKENS each, with flat
                            metadata, ready to embed + upsert to Pinecone
  - recipe.to_tree()     -> tree of Nodes (recipe title -> headers -> subheaders, text on each),
                            for writing your own chunker
  - recipe.problems()    -> reasons not to embed (block page, no recipe found, ...);
                            to_chunks() returns [] when there are any, unless force=True

Usage:
  python extract_recipe.py <url-or-html-file> [--tree | --chunks] [--force]
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

# --------------------------------------------------------------------------- #
# Embedding / quality settings
# --------------------------------------------------------------------------- #

# bge-base-en-v1.5 (used in simple_rag.py) silently truncates input after 512 tokens.
# Stay well under it; the estimate below is deliberately conservative.
DEFAULT_MAX_TOKENS = 400
# A fallback body shorter than this is almost certainly not a recipe page.
MIN_BODY_WORDS = 80
# Text that shows we got a bot-challenge / JS shell instead of the real page.
_BLOCK_PAGE = re.compile(
    r"just a moment|checking your browser|enable javascript|access denied|attention required|"
    r"verify you are human|are you a robot|captcha|request blocked",
    re.I,
)


def estimate_tokens(text: str) -> int:
    """
    Rough WordPiece estimate with no tokenizer dependency: every word and punctuation mark is a
    token, plus 25% for words split into sub-word pieces. Errs on the high side on purpose.
    """
    return int(len(re.findall(r"\w+|[^\w\s]", text)) * 1.25) + 1


def _split_long_line(line: str, budget: int) -> list[str]:
    """Last resort for a single step that is over budget: split by sentences, then words."""
    pieces, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", line):
        cand = f"{cur} {sent}".strip()
        if cur and estimate_tokens(cand) > budget:
            pieces.append(cur)
            cur = sent
        else:
            cur = cand
    if cur:
        pieces.append(cur)
    out = []
    for p in pieces:  # a single huge sentence: hard split on words
        words = p.split()
        while estimate_tokens(" ".join(words)) > budget and len(words) > 1:
            n = max(1, int(len(words) * budget / estimate_tokens(" ".join(words))))
            out.append(" ".join(words[:n]))
            words = words[n:]
        out.append(" ".join(words))
    return out


def _split_to_budget(text: str, budget: int) -> list[str]:
    """
    Greedy split of a Markdown section into parts under `budget` tokens, breaking only between
    lines (= between list items / steps). The current '## ' and '### ' headings are repeated at
    the top of each continuation part so every part keeps its structural context.
    """
    if estimate_tokens(text) <= budget:
        return [text]
    parts: list[str] = []
    cur: list[str] = []
    h2 = h3 = ""
    for line in text.split("\n"):
        if line.startswith("## "):
            h2, h3 = line, ""
        elif line.startswith("### "):
            h3 = line
        lines = _split_long_line(line, budget // 2) if estimate_tokens(line) > budget // 2 else [line]
        for ln in lines:
            if cur and estimate_tokens("\n".join(cur + [ln])) > budget:
                parts.append("\n".join(cur).strip())
                # Re-open the headings this continuation belongs to (unless ln is itself a heading).
                cur = []
                if h2 and ln != h2:
                    cur.append(h2 + " (continued)")
                if h3 and ln != h3:
                    cur.append(h3 + " (continued)")
            cur.append(ln)
    if any(ln.strip() for ln in cur):
        parts.append("\n".join(cur).strip())
    return [p for p in parts if p]


def normalize_url(url: str) -> str:
    """Same page -> same id: lowercase scheme/host, drop query, fragment, trailing slash, 'www.'."""
    from urllib.parse import urlsplit

    if not re.match(r"https?://", url, re.I):
        return str(Path(url).resolve())  # local file: absolute path so ids don't depend on cwd
    p = urlsplit(url)
    host = p.netloc.lower().removeprefix("www.")
    return f"{host}{p.path.rstrip('/') or '/'}"


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #


@dataclass
class Section:
    """A titled group of items, e.g. 'For the sauce' -> ['2 tbsp butter', ...]. Title may be ''."""

    title: str
    items: list[str]


@dataclass
class Node:
    """
    One header in a recipe's tree (see Recipe.to_tree). The root is always the recipe title.

    Recipe title                 level 0, kind "recipe"
      Ingredients                level 1, kind "ingredients"
        For the sauce            level 2, kind "ingredients"   texts: ["2 tbsp butter", ...]
    """

    title: str
    kind: str  # recipe | overview | ingredients | instructions | notes | nutrition | article
    level: int = 0  # depth in this tree, not the HTML h1-h6 number
    recipe_title: str | None = None  # set on every node below the root; None on the root itself
    path: list[str] = field(default_factory=list)  # titles from the root down to this node
    texts: list[str] = field(default_factory=list)  # one ingredient / step / paragraph each
    children: list[Node] = field(default_factory=list)  # subheaders

    def add_child(self, title: str, kind: str = "", texts: list[str] | None = None) -> Node:
        """Attach a subheader and return it. `kind` is inherited from this node unless given."""
        child = Node(
            title=title,
            kind=kind or self.kind,
            level=self.level + 1,
            recipe_title=self.path[0],
            path=self.path + [title],
            texts=list(texts or []),
        )
        self.children.append(child)
        return child

    def walk(self):
        """Yield this node, then every node below it, in page order."""
        yield self
        for child in self.children:
            yield from child.walk()


@dataclass
class Recipe:
    title: str = ""
    url: str = ""
    description: str = ""
    author: str = ""
    yields: str = ""
    prep_time: str = ""
    cook_time: str = ""
    total_time: str = ""
    total_minutes: int | None = None  # numeric, for Pinecone filters like total_minutes <= 30
    cuisine: list[str] = field(default_factory=list)
    category: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    ingredients: list[Section] = field(default_factory=list)
    instructions: list[Section] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    nutrition: dict[str, str] = field(default_factory=dict)
    rating: str = ""
    source: str = ""  # which extractor produced this: json-ld | microdata | heuristic
    body: str = ""  # fallback free text when no recipe structure could be found
    index: int = 0  # position on the page when a page holds several recipes
    article: str = ""  # Markdown of the blog text around the recipe card; only used by to_tree()

    # ----- quality checks -------------------------------------------------- #

    def has_content(self) -> bool:
        return any(s.items for s in self.ingredients) or any(s.items for s in self.instructions)

    def is_complete(self) -> bool:
        return any(s.items for s in self.ingredients) and any(s.items for s in self.instructions)

    def problems(self) -> list[str]:
        """Reasons this recipe shouldn't be embedded. Empty list == OK to embed."""
        issues = []
        if not self.title:
            issues.append("no title")
        if not self.is_complete():
            words = len(self.body.split())
            if _BLOCK_PAGE.search(self.body[:2000]) or _BLOCK_PAGE.search(self.title):
                issues.append("looks like a bot-block / JS-required page")
            elif self.has_content():
                missing = "instructions" if any(s.items for s in self.ingredients) else "ingredients"
                issues.append(f"{missing} missing (not in structured data or visible HTML)")
            elif words < MIN_BODY_WORDS:
                issues.append(f"no ingredients+instructions found and body is only {words} words")
        return issues

    def is_valid(self) -> bool:
        return not self.problems()

    # ----- rendering ------------------------------------------------------- #

    def _meta_lines(self) -> list[str]:
        pairs = [
            ("Author", self.author),
            ("Yield", self.yields),
            ("Prep time", self.prep_time),
            ("Cook time", self.cook_time),
            ("Total time", self.total_time),
            ("Cuisine", ", ".join(self.cuisine)),
            ("Category", ", ".join(self.category)),
            ("Keywords", ", ".join(self.keywords)),
            ("Rating", self.rating),
        ]
        return [f"{k}: {v}" for k, v in pairs if v]

    @staticmethod
    def _render_sections(sections: list[Section], numbered: bool) -> list[str]:
        out: list[str] = []
        for sec in sections:
            if sec.title:
                out.append(f"### {sec.title}")
            for i, item in enumerate(sec.items, 1):
                out.append(f"{i}. {item}" if numbered else f"- {item}")
            out.append("")
        return out

    def overview_text(self) -> str:
        lines = [f"# {self.title}" if self.title else "# Untitled recipe"]
        if self.description:
            lines += ["", self.description]
        meta = self._meta_lines()
        if meta:
            lines += [""] + meta
        return "\n".join(lines).strip()

    def ingredients_text(self) -> str:
        if not self.ingredients:
            return ""
        return "\n".join(["## Ingredients", ""] + self._render_sections(self.ingredients, False)).strip()

    def instructions_text(self) -> str:
        if not self.instructions:
            return ""
        return "\n".join(["## Instructions", ""] + self._render_sections(self.instructions, True)).strip()

    def notes_text(self) -> str:
        parts = []
        if self.notes:
            parts += ["## Notes", ""] + [f"- {n}" for n in self.notes] + [""]
        if self.nutrition:
            parts += ["## Nutrition (per serving)", ""] + [f"- {k}: {v}" for k, v in self.nutrition.items()]
        return "\n".join(parts).strip()

    def to_text(self) -> str:
        blocks = [
            self.overview_text(),
            self.ingredients_text(),
            self.instructions_text(),
            self.notes_text(),
            self.body,
        ]
        return "\n\n".join(b for b in blocks if b).strip() + "\n"

    def to_tree(self) -> Node:
        """
        The recipe as a tree of headers: title -> header -> subheader, with text on each node.

            for node in recipe.to_tree().walk():
                print(node.recipe_title, node.path, node.texts)

        Raises ValueError when the recipe has no title, because the title is always the root.
        """
        title = _one_line(self.title)
        if not title:
            raise ValueError(f"Can't build a tree without a recipe title: {self.url or 'unknown source'}")
        root = Node(title=title, kind="recipe", path=[title])

        overview = [t for t in map(_one_line, [self.description, *self._meta_lines()]) if t]
        if overview:
            root.add_child("Overview", "overview", overview)
        for name, sections in (("Ingredients", self.ingredients), ("Instructions", self.instructions)):
            if not any(s.items for s in sections):
                continue
            header = root.add_child(name, name.lower())
            for sec in sections:
                items = [_one_line(i) for i in sec.items]
                if sec.title:
                    header.add_child(_one_line(sec.title), texts=items)
                else:  # no subheader: the text belongs to the header itself
                    header.texts += items
        if self.notes:
            root.add_child("Notes", "notes", [_one_line(n) for n in self.notes])
        if self.nutrition:
            root.add_child("Nutrition (per serving)", "nutrition", [f"{k}: {v}" for k, v in self.nutrition.items()])
        if markdown := self.article or self.body:
            article = root.add_child("Article", "article")
            _add_markdown(article, markdown)
            if not article.texts and not article.children:
                root.children.remove(article)
        return root

    def recipe_id(self) -> str:
        """Stable id: normalised URL (+ recipe index on multi-recipe pages), else title, else content."""
        if self.url:
            key = normalize_url(self.url) + (f"#{self.index}" if self.index else "")
        else:
            key = self.title or self.to_text()
        return hashlib.sha1(key.encode()).hexdigest()[:12]

    def to_chunks(self, max_tokens: int = DEFAULT_MAX_TOKENS, force: bool = False) -> list[dict]:
        """
        Section-level chunks for embedding, each kept under `max_tokens` (estimated) so the
        embedding model never silently truncates. Oversized sections are split on item / line
        boundaries, never mid-step. Every chunk is prefixed with the recipe title and section so
        it stays self-describing once retrieved on its own. Metadata is flat as Pinecone requires.

        Returns [] for recipes that fail `problems()` unless force=True.
        """
        if not force and not self.is_valid():
            return []
        base_id = self.recipe_id()
        sections = [
            ("overview", self.overview_text()),
            ("ingredients", self.ingredients_text()),
            ("instructions", self.instructions_text()),
            ("notes", self.notes_text()),
            ("body", self.body),
        ]
        meta = {
            "title": self.title,
            "url": self.url,
            "cuisine": self.cuisine,
            "category": self.category,
            "total_time": self.total_time,
            "total_minutes": self.total_minutes,
            "extractor": self.source,
        }
        # Pinecone rejects null metadata values, so drop empties (but keep 0 minutes).
        meta = {k: v for k, v in meta.items() if v or v == 0 and v is not None}

        chunks = []
        for name, text in sections:
            if not text:
                continue
            parts = _split_to_budget(text, max_tokens - 20)  # leave room for the header line
            for i, part in enumerate(parts, 1):
                label = f"{name} (part {i} of {len(parts)})" if len(parts) > 1 else name
                header = f"Recipe: {self.title} | {label}\n\n" if self.title else ""
                content = part if (name == "overview" and len(parts) == 1) else header + part
                chunks.append(
                    {
                        "id": f"{base_id}#{name}" + (f"-{i}" if len(parts) > 1 else ""),
                        "text": content,
                        "metadata": {"section": name, "part": i, "text": content, **meta},
                    }
                )
        return chunks


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

_WS = re.compile(r"[ \t  ​]+")


def clean(text) -> str:
    """Unescape entities, strip any embedded HTML tags, and normalise whitespace."""
    if text is None:
        return ""
    if isinstance(text, dict):  # e.g. {"@type": "Thing", "name": "..."}
        text = text.get("name") or text.get("text") or ""
    if isinstance(text, (list, tuple)):  # e.g. "name": ["Foo"] -> "Foo", not "['Foo']"
        return " ".join(p for p in (clean(t) for t in text) if p)
    if not isinstance(text, str):
        text = str(text)
    text = html.unescape(text)
    # Only parse as HTML when it actually looks like a tag, so "160 < temp > 150" survives.
    if re.search(r"<\s*/?\s*[a-zA-Z][^>]*>", text):
        text = BeautifulSoup(re.sub(r"<br\s*/?>", "\n", text, flags=re.I), "lxml").get_text(" ")
    text = _WS.sub(" ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    # "salt , pepper" -> "salt, pepper", but leave " .5 cup" alone.
    text = re.sub(r" ([,.;:!?)])(?!\d)", r"\1", text)
    return text.strip()


def as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def text_list(value) -> list[str]:
    """Normalise 'a, b' / ['a', 'b'] / [{'name': 'a'}] into a clean list of strings."""
    out: list[str] = []
    for v in as_list(value):
        if isinstance(v, dict):
            v = v.get("name") or v.get("text") or ""
        v = clean(v)
        if v:
            out.extend(p.strip() for p in v.split(",") if p.strip())
    return list(dict.fromkeys(out))  # dedupe, keep order


_ISO_DURATION = re.compile(
    r"^P(?:(?P<d>\d+(?:\.\d+)?)D)?(?:T(?:(?P<h>\d+(?:\.\d+)?)H)?(?:(?P<m>\d+(?:\.\d+)?)M)?(?:(?P<s>\d+)S)?)?$",
    re.I,
)


def duration_minutes(value) -> int | None:
    """'PT1H30M' -> 90. None when the value isn't an ISO-8601 duration."""
    m = _ISO_DURATION.match(clean(value))
    if not m or not any(m.groupdict().values()):
        return None
    total = float(m["d"] or 0) * 1440 + float(m["h"] or 0) * 60 + float(m["m"] or 0) + float(m["s"] or 0) / 60
    return round(total)


def human_duration(value) -> str:
    """'PT1H30M' -> '1 hr 30 min'. Non-ISO strings are returned cleaned as-is."""
    total_min = duration_minutes(value)
    if total_min is None:
        return clean(value)
    if total_min == 0:
        return ""
    days, rem = divmod(total_min, 1440)
    hours, mins = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days} day{'s' if days > 1 else ''}")
    if hours:
        parts.append(f"{hours} hr")
    if mins:
        parts.append(f"{mins} min")
    return " ".join(parts)


def _total_minutes(total, prep, cook) -> int | None:
    """totalTime if present, else prepTime + cookTime when at least one is known."""
    if (t := duration_minutes(total)) is not None:
        return t
    p, c = duration_minutes(prep), duration_minutes(cook)
    return None if p is None and c is None else (p or 0) + (c or 0)


def name_of(value) -> str:
    """Author / publisher can be a string, a dict, or a list of either."""
    names = []
    for v in as_list(value):
        names.append(clean(v.get("name", "") if isinstance(v, dict) else v))
    return ", ".join(n for n in names if n)


# --------------------------------------------------------------------------- #
# 1. JSON-LD
# --------------------------------------------------------------------------- #


def _type_names(node: dict) -> list[str]:
    """'http://schema.org/Recipe' / 'schema:Recipe' / 'Recipe' -> 'recipe'."""
    return [re.split(r"[/:#]", str(t))[-1].lower() for t in as_list(node.get("@type"))]


def _is_recipe(node: dict) -> bool:
    return "recipe" in _type_names(node)


def _find_recipe_nodes(data) -> list[dict]:
    """Walk arbitrary JSON-LD (lists, @graph, nested objects) and collect Recipe nodes."""
    found = []
    if isinstance(data, list):
        for d in data:
            found += _find_recipe_nodes(d)
    elif isinstance(data, dict):
        if _is_recipe(data):
            found.append(data)
        for key in ("@graph", "mainEntity", "mainEntityOfPage", "itemListElement", "item"):
            if key in data:
                found += _find_recipe_nodes(data[key])
    return found


def _parse_instructions(value) -> list[Section]:
    """
    recipeInstructions may be: a string, a list of strings, a list of HowToStep,
    a list of HowToSection (each with itemListElement of HowToStep), or a mix.
    """
    if isinstance(value, str):
        # One big string: use <li>/<p> if it's real HTML, otherwise newlines (<br> -> newline),
        # then split inline numbering like "1. Mix. 2. Bake.".
        steps: list[str] = []
        if re.search(r"<\s*(li|p)\b", value, re.I):
            soup = BeautifulSoup(value, "lxml")
            steps = [clean(el.get_text(" ")) for el in soup.find_all(["li", "p"])]
        if not any(steps):
            text = html.unescape(re.sub(r"<br\s*/?>", "\n", value, flags=re.I))
            if re.search(r"<\s*/?\s*[a-zA-Z][^>]*>", text):
                text = BeautifulSoup(text, "lxml").get_text("\n")
            steps = []
            for line in re.split(r"\n+", text):
                steps += re.split(r"(?:^|\s)\d{1,2}[.)]\s+(?=[A-Z])", line)
        steps = [s for s in (clean(s) for s in steps) if s]
        return [Section("", steps)] if steps else []

    sections: list[Section] = []
    loose = Section("", [])
    for item in as_list(value):
        if isinstance(item, str):
            if s := clean(item):
                loose.items.append(s)
        elif isinstance(item, dict):
            types = _type_names(item)
            if "howtosection" in types:
                if loose.items:
                    sections.append(loose)
                    loose = Section("", [])
                sub = _parse_instructions(item.get("itemListElement", []))
                steps = [s for sec in sub for s in sec.items]
                if steps:
                    sections.append(Section(clean(item.get("name", "")), steps))
            else:  # HowToStep / HowToDirection / untyped
                text = clean(item.get("text") or item.get("description") or "")
                if not text and item.get("itemListElement"):
                    # HowToStep whose content lives in nested HowToDirection / HowToTip items.
                    sub = _parse_instructions(item["itemListElement"])
                    text = " ".join(s for sec in sub for s in sec.items)
                text = text or clean(item.get("name"))
                if text:
                    loose.items.append(text)
        elif isinstance(item, list):
            for sec in _parse_instructions(item):
                loose.items.extend(sec.items)
    if loose.items:
        sections.append(loose)
    return sections


_NUTRITION_LABELS = {
    "calories": "Calories",
    "carbohydrateContent": "Carbohydrates",
    "cholesterolContent": "Cholesterol",
    "fatContent": "Fat",
    "fiberContent": "Fiber",
    "proteinContent": "Protein",
    "saturatedFatContent": "Saturated fat",
    "sodiumContent": "Sodium",
    "sugarContent": "Sugar",
    "transFatContent": "Trans fat",
    "unsaturatedFatContent": "Unsaturated fat",
    "servingSize": "Serving size",
}


def _recipe_from_jsonld(node: dict) -> Recipe:
    r = Recipe(source="json-ld")
    r.title = clean(node.get("name") or node.get("headline"))
    r.description = clean(node.get("description"))
    r.author = name_of(node.get("author"))
    yields = [clean(y) for y in as_list(node.get("recipeYield"))]
    # Sites often give ["4", "4 servings"]; keep the most descriptive.
    r.yields = max(yields, key=len) if yields else ""
    r.prep_time = human_duration(node.get("prepTime"))
    r.cook_time = human_duration(node.get("cookTime"))
    r.total_time = human_duration(node.get("totalTime"))
    r.total_minutes = _total_minutes(node.get("totalTime"), node.get("prepTime"), node.get("cookTime"))
    r.cuisine = text_list(node.get("recipeCuisine"))
    r.category = text_list(node.get("recipeCategory"))
    r.keywords = text_list(node.get("keywords"))

    ingredients = [clean(i) for i in as_list(node.get("recipeIngredient") or node.get("ingredients"))]
    if ingredients := [i for i in ingredients if i]:
        r.ingredients = [Section("", ingredients)]
    r.instructions = _parse_instructions(node.get("recipeInstructions"))

    nutrition = node.get("nutrition") or {}
    if isinstance(nutrition, dict):
        for key, label in _NUTRITION_LABELS.items():
            if v := clean(nutrition.get(key)):
                r.nutrition[label] = v

    rating = node.get("aggregateRating")
    if isinstance(rating, dict) and rating.get("ratingValue"):
        try:
            value = f"{float(rating['ratingValue']):.1f}"
        except (TypeError, ValueError):
            value = clean(rating["ratingValue"])
        count = rating.get("ratingCount") or rating.get("reviewCount")
        r.rating = f"{value}/{rating.get('bestRating', 5)}" + (f" ({count} ratings)" if count else "")
    return r


def extract_jsonld(soup: BeautifulSoup) -> list[Recipe]:
    """Every Recipe node with real content, in page order (roundup pages have several)."""
    recipes: list[Recipe] = []
    for script in soup.find_all("script", type=re.compile(r"ld\+json", re.I)):
        raw = script.string or script.get_text()
        # Some CMSes wrap the JSON in <!-- --> or CDATA markers.
        raw = re.sub(r"^\s*(<!--|//\s*<!\[CDATA\[|<!\[CDATA\[)|(-->|//\s*\]\]>|\]\]>)\s*$", "", raw or "")
        if not raw.strip():
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Some sites emit trailing commas / control chars; try a light repair.
            try:
                data = json.loads(re.sub(r",\s*([}\]])", r"\1", raw.replace("\n", " ")), strict=False)
            except json.JSONDecodeError:
                continue
        for node in _find_recipe_nodes(data):
            recipe = _recipe_from_jsonld(node)
            if recipe.has_content():
                recipes.append(recipe)
    return recipes


# --------------------------------------------------------------------------- #
# 2. Microdata
# --------------------------------------------------------------------------- #


def _itemprop_value(el: Tag) -> str:
    for attr in ("content", "datetime"):
        if el.has_attr(attr):
            return clean(el[attr])
    return clean(el.get_text(" "))


def extract_microdata(soup: BeautifulSoup) -> Recipe | None:
    scope = soup.find(True, attrs={"itemtype": re.compile(r"schema\.org/Recipe", re.I)})
    if not scope:
        return None

    def owned_by_scope(el: Tag) -> bool:
        """True if `el` belongs to the Recipe itself, not a nested Person / Review / Nutrition item."""
        for parent in el.parents:
            if parent is scope:
                return True
            if parent.has_attr("itemscope") or parent.has_attr("itemtype"):
                return False
        return False

    def props(name: str) -> list[str]:
        return [_itemprop_value(e) for e in scope.find_all(attrs={"itemprop": name}) if owned_by_scope(e)]

    def first(name: str) -> str:
        vals = props(name)
        return vals[0] if vals else ""

    r = Recipe(source="microdata")
    r.title = first("name")
    r.description = first("description")
    author = scope.find(attrs={"itemprop": "author"})
    if author:
        inner = author.find(attrs={"itemprop": "name"})
        r.author = _itemprop_value(inner or author)
    r.yields = first("recipeYield")
    r.prep_time = human_duration(first("prepTime"))
    r.cook_time = human_duration(first("cookTime"))
    r.total_time = human_duration(first("totalTime"))
    r.total_minutes = _total_minutes(first("totalTime"), first("prepTime"), first("cookTime"))
    r.cuisine = text_list(props("recipeCuisine"))
    r.category = text_list(props("recipeCategory"))
    r.keywords = text_list(first("keywords"))

    ingredients = [i for i in props("recipeIngredient") or props("ingredients") if i]
    if ingredients:
        r.ingredients = [Section("", ingredients)]

    steps: list[str] = []
    for el in scope.find_all(attrs={"itemprop": "recipeInstructions"}):
        if not owned_by_scope(el):
            continue
        lis = el.find_all("li")
        steps += [clean(li.get_text(" ")) for li in lis] if lis else [_itemprop_value(el)]
    if steps := [s for s in steps if s]:
        r.instructions = [Section("", steps)]

    return r if r.has_content() else None


# --------------------------------------------------------------------------- #
# 3. HTML heuristics
# --------------------------------------------------------------------------- #

# Elements that never carry recipe content.
_DROP_TAGS = ["script", "style", "noscript", "iframe", "svg", "form", "button", "nav", "footer", "aside", "header"]
# class/id fragments that mark boilerplate (ads, social, comments, ...).
_NOISE = re.compile(
    r"(^|[-_ ])(ad|ads|advert\w*|banner|comment\w*|cookie\w*|share|sharing|social|newsletter|subscribe|"
    r"related|sidebar|popup|modal|promo\w*|breadcrumb\w*|jump-to|print|rating\w*|review\w*)($|[-_ ])",
    re.I,
)
_INGREDIENT_HINT = re.compile(r"ingredient", re.I)
_INSTRUCTION_HINT = re.compile(r"instruction|direction|method|preparation|steps", re.I)
_GENERIC_HEADER = re.compile(
    r"(recipe\s+)?(ingredients?|instructions?|directions?|method|preparation|steps|notes?|tips)", re.I
)
_NOTES_HINT = re.compile(r"recipe[-_]?notes|\bnotes\b|\btips\b", re.I)


def _attr_text(el: Tag) -> str:
    classes = el.get("class") or []
    if isinstance(classes, str):
        classes = [classes]
    return " ".join(classes) + " " + str(el.get("id") or "")


def _strip_noise(root: Tag) -> None:
    for tag in root.find_all(_DROP_TAGS):
        tag.decompose()
    for el in root.find_all(True):
        if el.decomposed or el.name in ("html", "body", "main", "article"):
            continue
        if _NOISE.search(_attr_text(el)):
            el.decompose()


def _is_standalone_label(strong: Tag) -> bool:
    """
    A <strong> is a group heading ('For the sauce:') only when it's not inside a list item and
    it makes up all of its parent's text (so '<p><strong>For the dough:</strong></p>' counts).
    '<li><span><strong>1 cup</strong> flour' is emphasis, not a heading.
    """
    if strong.find_parent("li"):
        return False
    parent_text = clean(strong.parent.get_text(" ")) if strong.parent else ""
    return clean(strong.get_text(" ")) == parent_text


def _text_items(container: Tag) -> list[str]:
    """Items from <li> if there are any, otherwise from paragraphs / leaf divs (common for notes)."""
    if container.find("li"):
        return [i for s in _sections_from_container(container) for i in s.items]
    items = []
    for el in container.find_all(["p", "div"]):
        if el.name == "div" and el.find(["p", "div"]):
            continue  # only leaf divs, so text isn't collected twice
        text = clean(el.get_text(" "))
        if text and not _GENERIC_HEADER.fullmatch(text.rstrip(":")):
            items.append(text)
    return items


def _sections_from_container(container: Tag) -> list[Section]:
    """Turn a container into titled groups: headings start new groups, <li>s become items."""
    sections: list[Section] = []
    current = Section("", [])
    for el in container.find_all(["h2", "h3", "h4", "h5", "h6", "strong", "li"]):
        if el.name == "li":
            if el.find("li"):  # skip wrappers of nested lists; leaves are collected
                continue
            if t := clean(el.get_text(" ")):
                current.items.append(t)
        elif el.name != "strong" or _is_standalone_label(el):
            title = clean(el.get_text(" ")).rstrip(":")
            if not title or _GENERIC_HEADER.fullmatch(title):
                continue  # skip the generic "Ingredients" / "Instructions" header itself
            if current.items:
                sections.append(current)
            current = Section(title, [])
    if current.items:
        sections.append(current)
    return sections


def _best_container(
    root: Tag, hint: re.Pattern, need_list: bool = True, exclude: tuple[Tag, ...] = ()
) -> Tag | None:
    """
    Outermost element whose class/id matches `hint` and that contains list items (or any text).
    Elements equal to, inside, or wrapping anything in `exclude` are skipped.
    """

    def related(el: Tag, other: Tag) -> bool:
        return el is other or other in el.parents or el in other.parents

    candidates = [
        el
        for el in root.find_all(True)
        if hint.search(_attr_text(el))
        and (el.find("li") if need_list else clean(el.get_text(" ")))
        and not any(related(el, x) for x in exclude)
    ]
    if not candidates:
        # Try a heading named e.g. "Ingredients" followed by a list.
        for h in root.find_all(["h2", "h3", "h4"]):
            if hint.search(h.get_text()) and (lst := h.find_next(["ul", "ol"])):
                return lst
        return None
    # Prefer the candidate that holds the most <li>, then the outermost one.
    return max(candidates, key=lambda el: (len(el.find_all("li")), -len(list(el.parents))))


_INLINE_TAGS = {"a", "abbr", "b", "cite", "code", "em", "i", "mark", "small", "span", "strong", "sub", "sup", "time", "u"}


def html_to_markdown(root: Tag) -> str:
    """Generic structure-preserving conversion: headings, paragraphs, lists, tables."""
    lines: list[str] = []

    def walk(el):
        # Loose text sitting directly in a container (e.g. <div>Chop onions<br>Simmer</div>).
        loose: list[str] = []

        def flush():
            if t := clean(" ".join(loose)):
                lines.extend([t, ""])
            loose.clear()

        for child in el.children:
            if isinstance(child, NavigableString):
                if type(child) is NavigableString:  # skip Comment / CData / Doctype subclasses
                    loose.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name in _INLINE_TAGS:
                loose.append(child.get_text(" "))
                continue
            if name == "br":
                flush()
                continue
            flush()
            if name and re.fullmatch(r"h[1-6]", name):
                if t := clean(child.get_text(" ")):
                    lines.extend(["", "#" * int(name[1]) + " " + t, ""])
            elif name in ("ul", "ol"):
                for i, li in enumerate(child.find_all("li", recursive=False), 1):
                    if t := clean(li.get_text(" ")):
                        lines.append(f"{i}. {t}" if name == "ol" else f"- {t}")
                lines.append("")
            elif name == "table":
                for row in child.find_all("tr"):
                    cells = [clean(c.get_text(" ")) for c in row.find_all(["th", "td"])]
                    if any(cells):
                        lines.append("| " + " | ".join(cells) + " |")
                lines.append("")
            elif name in ("p", "blockquote", "figcaption", "pre"):
                if t := clean(child.get_text(" ")):
                    lines.extend([t, ""])
            else:
                walk(child)
        flush()

    walk(root)
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _one_line(text: str) -> str:
    """Collapse line breaks left over from how the HTML source was wrapped."""
    return " ".join(text.split())


def _markdown_blocks(markdown: str) -> list[tuple[int, str]]:
    """
    Split html_to_markdown() output into (heading level, text) pairs, level 0 meaning plain text.
    Each paragraph, list item and table row is its own block; list markers are removed.
    """
    blocks: list[tuple[int, str]] = []
    continues = False  # a line right after another one is the same sentence, wrapped in the source
    for line in markdown.split("\n"):
        line = line.strip()
        if not line:
            continues = False
        elif m := re.match(r"(#{1,6}) (.+)", line):
            blocks.append((len(m[1]), m[2]))
            continues = True
        elif m := re.match(r"(?:-|\d{1,3}\.) (.+)", line):
            blocks.append((0, m[1]))
            continues = True
        elif continues and not line.startswith("| "):
            level, text = blocks[-1]
            blocks[-1] = (level, f"{text} {line}")
        else:
            blocks.append((0, line))
            continues = True
    return blocks


def _add_markdown(parent: Node, markdown: str) -> None:
    """
    Hang Markdown headings and their text under `parent`, nested by heading level: an h3 goes
    under the h2 before it, even when a level is skipped. An h1, or a heading that just repeats the
    recipe title, doesn't become a node (the root is the title); its text goes on `parent`.
    """
    open_nodes = [(0, parent)]  # the chain of headers we're currently inside, outermost first
    for level, text in _markdown_blocks(markdown):
        if level:
            text = text.lstrip("-–— ") or text  # "– Preparation" -> "Preparation"
        if not level:
            open_nodes[-1][1].texts.append(text)
        elif level == 1 or text.casefold() == parent.path[0].casefold():
            del open_nodes[1:]
        else:
            while open_nodes[-1][0] >= level:
                open_nodes.pop()
            open_nodes.append((level, open_nodes[-1][1].add_child(text)))

    def prune(node: Node) -> None:
        for child in node.children:
            prune(child)
        node.children = [c for c in node.children if c.texts or c.children]

    prune(parent)


# Wrappers that the common recipe plugins put around the recipe card.
_CARD_SELECTOR = ".wprm-recipe-container, .tasty-recipes, .mv-create-card, .easyrecipe, .zrdn-recipe-container"


def _extract_article(soup: BeautifulSoup, recipes: list[Recipe]) -> str:
    """Markdown of the page's text without the recipe card(s). Mutates `soup`."""
    root = soup.find("main") or soup.find("article") or soup.body or soup
    _strip_noise(root)
    for card in root.select(_CARD_SELECTOR):
        if not card.decomposed:
            card.decompose()

    def key(text: str) -> str:
        return _one_line(text).casefold()

    known = {key(i) for r in recipes for s in r.ingredients + r.instructions for i in s.items}
    # Notes aren't in `known`: they can come from an article list ("Tips"), whose headers we want to keep.

    # Unknown plugin: the card is the closest element holding both lists, as long as it is mostly
    # recipe text. Otherwise it's the whole post, and only the repeated lines are dropped below.
    ing, ins = _best_container(root, _INGREDIENT_HINT), _best_container(root, _INSTRUCTION_HINT)
    if ing is not None and ins is not None:
        ing_parents = [ing, *ing.parents]
        card = next((p for p in [ins, *ins.parents] if any(p is q for q in ing_parents)), None)
        if card is not None and card is not root and card not in root.parents:
            in_lists = sum(len(t) for li in card.find_all("li") if (t := key(clean(li.get_text(" ")))) in known)
            if in_lists * 2 >= len(key(card.get_text(" "))):
                card.decompose()

    blocks = [(lvl, t) for lvl, t in _markdown_blocks(html_to_markdown(root)) if lvl or key(t) not in known]
    return "\n\n".join(f"{'#' * lvl} {t}" if lvl else t for lvl, t in blocks)


def _page_title(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    if h1 and (t := clean(h1.get_text(" "))):
        return t
    og = soup.find("meta", property="og:title")
    if og and og.get("content"):
        return clean(og["content"])
    return clean(soup.title.get_text(" ")) if soup.title else ""


def _heuristic_parts(soup: BeautifulSoup) -> tuple[list[Section], list[Section], list[str], Tag]:
    """Ingredients / instructions / notes found by class names or headings. Mutates `soup`."""
    root = soup.find("main") or soup.find("article") or soup.body or soup
    _strip_noise(root)
    ing = _best_container(root, _INGREDIENT_HINT)
    ins = _best_container(root, _INSTRUCTION_HINT)
    if ing is not None and ins is not None and (ing is ins or ins in ing.parents or ing in ins.parents):
        # One wrapper holds both lists, so we can't tell them apart reliably.
        ing = ins = None
    ingredients = _sections_from_container(ing) if ing is not None else []
    instructions = _sections_from_container(ins) if ins is not None else []
    notes: list[str] = []
    found = tuple(x for x in (ing, ins) if x is not None)
    if found:
        if (n := _best_container(root, _NOTES_HINT, need_list=False, exclude=found)) is not None:
            notes = _text_items(n)
    return ingredients, instructions, notes, root


def extract_heuristic(soup: BeautifulSoup) -> Recipe:
    r = Recipe(source="heuristic")
    r.title = _page_title(soup)
    desc = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", property="og:description")
    if desc and desc.get("content"):
        r.description = clean(desc["content"])

    r.ingredients, r.instructions, r.notes, root = _heuristic_parts(soup)
    if not r.is_complete():
        # No identifiable recipe structure: keep the whole main content, structure preserved.
        r.ingredients, r.instructions, r.notes = [], [], []
        body = html_to_markdown(root)
        if r.title:  # the overview already carries the title; don't repeat its heading
            body = re.sub(rf"^#{{1,2}} {re.escape(r.title)}\s*", "", body)
        r.body = body
    return r


def _soup(html_text: str | bytes, encoding: str | None = None) -> BeautifulSoup:
    if isinstance(html_text, bytes):
        return BeautifulSoup(html_text, "lxml", from_encoding=encoding)
    return BeautifulSoup(html_text, "lxml")


def _fill_from_html(recipe: Recipe, html_text: str | bytes, encoding: str | None) -> None:
    """
    Structured data is sometimes incomplete. Fill what's missing from the visible HTML:
      - missing ingredients or instructions
      - ingredient groups ('For the sauce') when JSON-LD gave the same items as one flat list
      - instruction groups, under the same condition
    """
    ingredients, instructions, notes, _ = _heuristic_parts(_soup(html_text, encoding))
    flat = [i for s in recipe.ingredients for i in s.items]
    grouped = [i for s in ingredients for i in s.items]
    if not flat and grouped:
        recipe.ingredients = ingredients
    elif len(ingredients) > 1 and len(recipe.ingredients) == 1 and len(grouped) == len(flat):
        recipe.ingredients = ingredients
    if not recipe.instructions and instructions:
        recipe.instructions = instructions
    elif len(instructions) > 1 and len(recipe.instructions) == 1 and not recipe.instructions[0].title:
        # Same rule as ingredients: take the page's step groups only when no step is lost or added.
        if sum(len(s.items) for s in instructions) == len(recipe.instructions[0].items):
            recipe.instructions = instructions
    if not recipe.notes and notes:
        recipe.notes = notes
    if recipe.ingredients is ingredients or recipe.instructions is instructions:
        recipe.source += "+html"


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def extract_recipes(html_text: str | bytes, url: str = "", encoding: str | None = None) -> list[Recipe]:
    """
    Every recipe on the page (roundup posts can hold several). Always returns at least one
    Recipe; check `recipe.problems()` before embedding it.

    Pass bytes when you can: BeautifulSoup then honours the page's <meta charset>, which avoids
    mojibake like 'crÃ¨me' when the server doesn't declare an encoding.
    """
    soup = _soup(html_text, encoding)
    page_title = _page_title(soup)

    recipes = extract_jsonld(soup)
    if not recipes and (micro := extract_microdata(soup)):
        recipes = [micro]
    if len(recipes) == 1 and not (recipes[0].is_complete() and len(recipes[0].ingredients) > 1):
        _fill_from_html(recipes[0], html_text, encoding)
    if not recipes:
        recipes = [extract_heuristic(soup)]

    for i, r in enumerate(recipes):
        r.url, r.index = url, (i if len(recipes) > 1 else 0)
        if not r.title and len(recipes) == 1:  # structured data occasionally omits the name
            r.title = page_title
    if not recipes[0].body:  # body already holds the whole page when no recipe card was found
        recipes[0].article = _extract_article(_soup(html_text, encoding), recipes)
    return recipes


def extract_recipe(html_text: str | bytes, url: str = "", encoding: str | None = None) -> Recipe:
    """The first (usually only) recipe on the page. See extract_recipes()."""
    return extract_recipes(html_text, url, encoding)[0]


def fetch_html(url: str, timeout: int = 20) -> tuple[bytes, str | None]:
    """Raw bytes + the charset the server declared (None if it didn't declare one)."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    m = re.search(r"charset=([\w-]+)", resp.headers.get("Content-Type", ""), re.I)
    return resp.content, (m.group(1) if m else None)


def load_all(source: str) -> list[Recipe]:
    """Accept a URL or a path to a saved .html file."""
    if re.match(r"https?://", source):
        content, encoding = fetch_html(source)
        return extract_recipes(content, url=source, encoding=encoding)
    return extract_recipes(Path(source).read_bytes(), url=source)


def load(source: str) -> Recipe:
    return load_all(source)[0]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    recipes = load_all(args[0])
    force = "--force" in sys.argv
    for r in recipes:
        if problems := r.problems():
            note = "embedding anyway (--force)" if force else "skipped by to_chunks(); use --force to override"
            print(f"WARNING [{r.title or 'untitled'}]: {'; '.join(problems)} - {note}", file=sys.stderr)
    if "--tree" in sys.argv:
        for r in recipes:
            try:
                tree = r.to_tree()
            except ValueError as e:
                print(f"WARNING: {e}", file=sys.stderr)
                continue
            for node in tree.walk():
                print(f"{'    ' * node.level}{node.title}  [{node.kind}, level {node.level}]")
                for text in node.texts:
                    print(f"{'    ' * node.level}  - {text}")
    elif "--chunks" in sys.argv:
        chunks = [c for r in recipes for c in r.to_chunks(force=force)]
        print(json.dumps(chunks, indent=2, ensure_ascii=False))
    else:
        print(f"[{len(recipes)} recipe(s), extracted via {', '.join(r.source for r in recipes)}]\n", file=sys.stderr)
        print("\n---\n\n".join(r.to_text() for r in recipes))
