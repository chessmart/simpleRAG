# extract_recipe.py: silent-failure review

Review date: 2026-11-22. Each finding was reproduced with a small in-memory HTML probe unless marked *inferred*.
Status: **Fixed** = changed in `extract_recipe.py` and re-verified · **Open** = known, not yet addressed.

## Verdict: is the text good enough to embed?

- **Before the fixes:** usable only for sites with clean JSON-LD.
  - Every page that fell back to plain-HTML extraction crashed.
  - Three problems silently degraded retrieval even on good sites:
    - Pages without a declared charset produced mojibake (`crÃ¨me`).
    - Chunk ids could collide and overwrite each other in Pinecone.
    - Long instruction chunks went over the embedding model's limit and were cut off. On the Simply Recipes pizza page, instructions were about 1,800 estimated tokens and bge-base keeps only the first 512.
- **After the fixes:** chunks are under about 400 estimated tokens and keep their heading context. Ids are stable and unique, text decodes correctly, and pages that aren't recipes are refused by `to_chunks()` instead of being embedded as noise.

## A. Crash

| # | Finding | Status |
|---|---|---|
| A1 | `html_to_markdown` raised `UnboundLocalError` on every call (`lines +=` inside the nested `walk()` rebinds `lines`). Every body-fallback page crashed. | Fixed |

## B. Silent failures: content lost or wrong

| # | Finding | Status |
|---|---|---|
| B1 | JSON-LD `@type: "http://schema.org/Recipe"` / `"schema:Recipe"` wasn't recognised. | Fixed |
| B2 | Only the first recipe on a page was returned (roundup posts lost the rest). | Fixed: `extract_recipes()` / `load_all()` |
| B3 | Partial JSON-LD (ingredients but no instructions) was accepted, and the HTML was never checked. | Fixed: missing parts filled from HTML (`source` becomes `json-ld+html`) |
| B4 | An instruction string containing `<br>` or a stray `<` lost every step; the empty section still counted as "found". | Fixed |
| B5 | `"1. Mix. 2. Bake."` stayed as a single step. | Fixed |
| B6 | A HowToStep with only nested HowToDirection/HowToTip items was dropped. | Fixed |
| B7 | Non-string values were stringified: `name: ["Foo"]` → `"['Foo']"`. | Fixed |
| B8 | Microdata used nested itemprops: the author's `name` became the recipe title. | Fixed |
| B9 | `<li><span><strong>1 cup</strong> flour` produced a fake `### 1 cup` sub-heading. | Fixed |
| B10 | Notes written as paragraphs (no `<li>`) were dropped. | Fixed |
| B11 | Body fallback skipped text sitting directly in `<div>` / `<span>` / `<br>`. | Fixed |
| B12 | Heading fallback ("Ingredients" heading followed by a list) only takes the **first** list. | Open |
| B13 | One wrapper holding both lists. | Partly fixed: no longer mixes the two lists; falls back to body text instead |
| B14 | Noise filtering can over-delete: a recipe card inside `<header>`/`<aside>`, or class tokens `print`, `rating`, `review`, `ad`. *inferred* | Open |
| B15 | JSON-LD wrapped in `<!-- -->` / CDATA was skipped. | Fixed. Several JSON objects in one script is still Open |
| B16 | `clean()` corrupted `"add .5 cup"` → `"add.5 cup"`, and mangled text like `160 < temp > 150` as if it were HTML. | Fixed |
| B17 | `P1W` / `PT` durations pass through as raw strings. | Open (rare) |

## C. Fetch / encoding

| # | Finding | Status |
|---|---|---|
| C1 | `resp.text` fell back to ISO-8859-1 when no charset was declared: `crème 350°F` → `crÃ¨me 350Â°F`. | Fixed: raw bytes go to BeautifulSoup, which honours `<meta charset>` |
| C2 | Bot-block / JS-only pages (HTTP 200) were embedded as junk. | Fixed: `Recipe.problems()` flags them; `to_chunks()` returns `[]` |
| C3 | Local files read with `errors="replace"` silently inserted U+FFFD. | Fixed as a side effect: files are read as bytes and the encoding is detected |

## D. Embedding / Pinecone readiness

| # | Finding | Status |
|---|---|---|
| D1 | Ids collided when a recipe had no URL and no title (`sha1("")`). The same page under different URLs (`www.`, query string, trailing slash) got different ids. | Fixed: normalised URL, recipe index on multi-recipe pages, content hash as a last resort |
| D2 | No chunk size limit; bge-base truncates after 512 tokens. | Fixed: `to_chunks(max_tokens=400)` splits between steps and repeats `## / ###` headings as "(continued)". The token count is a dependency-free estimate (~1.25 × word+punctuation count) |
| D3 | "Untitled recipe" overviews and non-recipe pages were embedded as noise. | Fixed: invalid recipes produce no chunks unless `force=True` / `--force` |
| D4 | Time was only a display string, so it couldn't be filtered numerically. | Fixed: `total_minutes` (int) added to metadata |
| D5 | `pinecone_play.py` creates a 1536-dim index, but bge-base produces 768-dim vectors. | Open: outside this file |

## Remaining caveats for the embedding step

- **Token estimate:** the count is approximate. If you switch embedding models, check `DEFAULT_MAX_TOKENS` against the model's real limit, or swap `estimate_tokens()` for the model's tokenizer.
- **Metadata size:** `metadata.text` duplicates the chunk text. That's fine under Pinecone's 40 KB per-vector metadata limit at these chunk sizes.
- **Ingredient groups:** groups from the visible HTML are used only when the HTML has the same number of items as the flat JSON-LD list. Otherwise the flat list is kept.
