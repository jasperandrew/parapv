"""Collect Stanza-verified, multi-sense PV examples from English Wiktionary."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import os
import re
import time
import warnings
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import common as C


API_URL = "https://en.wiktionary.org/w/api.php"
CATEGORY = "Category:English phrasal verbs"
DEFAULT_OUT_NAME = C.DATA_DIR / "wiktionary_inventory"
USER_AGENT = "phrasal-verbs-2026-research/1.0 (candidate inventory; contact: local project)"
BATCH_SIZE = 50
REQUEST_INTERVAL_SECONDS = 1.0
MAX_RETRIES = 5

LANGUAGE_HEADING = re.compile(r"^==\s*English\s*==\s*$", re.MULTILINE)
HEADING = re.compile(r"^(?P<marks>={2,})\s*(?P<title>.*?)\s*(?P=marks)\s*$", re.MULTILINE)

# Provenance: English Wiktionary's "Category:English phrasal verbs", retrieved
# through the MediaWiki API. This is a candidate inventory, not lexical gold.
#
# Sense-count definition: count top-level # definition lines in every English
# Verb section. Nested subsenses and examples are excluded. Examples passing
# Both parsers are run on explicit usage examples; quotation templates are
# excluded. The sentence CSV retains the examples and their revision metadata.


def api_get(parameters: dict[str, str]) -> dict:
    """Make a paced API request, respecting transient rate-limit responses."""
    request = Request(
        f"{API_URL}?{urlencode(parameters)}",
        headers={"User-Agent": USER_AGENT},
    )
    for attempt in range(MAX_RETRIES):
        try:
            with urlopen(request, timeout=60) as response:
                payload = json.load(response)
            time.sleep(REQUEST_INTERVAL_SECONDS)
            return payload
        except HTTPError as error:
            if error.code != 429 or attempt == MAX_RETRIES - 1:
                raise
            retry_after = error.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** (attempt + 1)
            print(f"Wiktionary rate limit reached; waiting {delay:g}s before retrying.")
            time.sleep(delay)
    raise AssertionError("Unreachable")


def category_members(limit: int | None = None) -> list[str]:
    """Return every main-namespace entry currently in the target category."""
    members = []
    continuation: dict[str, str] = {}
    while True:
        page_limit = "max" if limit is None else str(min(500, limit - len(members)))
        payload = api_get({
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": CATEGORY,
            "cmnamespace": "0",
            "cmtype": "page",
            "cmlimit": page_limit,
            **continuation,
        })
        members.extend(item["title"] for item in payload["query"]["categorymembers"])
        if limit is not None and len(members) >= limit:
            return members[:limit]
        continuation = payload.get("continue", {})
        if not continuation:
            return members


def english_verb_sense_count(wikitext: str) -> int:
    """Count top-level definition lines in English Verb sections only."""
    return sum(
        sum(1 for line in section.splitlines() if re.match(r"^#(?![#*:;])", line))
        for section in english_verb_sections(wikitext)
    )


def english_verb_sections(wikitext: str) -> list[str]:
    """Return the wikitext body of each English Verb section."""
    language = LANGUAGE_HEADING.search(wikitext)
    if language is None:
        return []
    next_language = re.search(r"^==[^=].*?==\s*$", wikitext[language.end():], re.MULTILINE)
    english = wikitext[language.end(): language.end() + next_language.start() if next_language else None]
    headings = list(HEADING.finditer(english))
    sections = []
    for index, heading in enumerate(headings):
        if heading.group("title").strip() != "Verb":
            continue
        level = len(heading.group("marks"))
        end = len(english)
        for following in headings[index + 1:]:
            if len(following.group("marks")) <= level:
                end = following.start()
                break
        sections.append(english[heading.end():end])
    return sections


def _split_template_parameters(template: str) -> list[str]:
    """Split template parameters while preserving pipes inside nested markup."""
    fields, field, depth, link_depth, index = [], [], 0, 0, 0
    while index < len(template):
        pair = template[index:index + 2]
        if pair == "{{":
            depth += 1
            field.append(pair)
            index += 2
        elif pair == "}}" and depth:
            depth -= 1
            field.append(pair)
            index += 2
        elif pair == "[[":
            link_depth += 1
            field.append(pair)
            index += 2
        elif pair == "]]" and link_depth:
            link_depth -= 1
            field.append(pair)
            index += 2
        elif template[index] == "|" and depth == 0 and link_depth == 0:
            fields.append("".join(field).strip())
            field = []
            index += 1
        else:
            field.append(template[index])
            index += 1
    fields.append("".join(field).strip())
    return fields


def _template_bodies(text: str):
    """Yield outermost template bodies from a line of wikitext."""
    index = 0
    while index < len(text):
        start = text.find("{{", index)
        if start == -1:
            return
        depth, cursor = 1, start + 2
        while cursor < len(text) and depth:
            pair = text[cursor:cursor + 2]
            if pair == "{{":
                depth += 1
                cursor += 2
            elif pair == "}}":
                depth -= 1
                cursor += 2
            else:
                cursor += 1
        if depth:
            return
        yield text[start + 2:cursor - 2]
        index = cursor


def _plain_example_text(text: str) -> str:
    """Remove common display markup from an extracted example in memory."""
    text = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"'{2,}", "", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def english_verb_examples(wikitext: str, page_title: str, revision_id: int):
    """Yield (sense index, sentence, source URL, attribution, license) examples."""
    revision_url = wiktionary_revision_url(page_title, revision_id)
    sense_index = 0
    for section in english_verb_sections(wikitext):
        for line in section.splitlines():
            if re.match(r"^#(?![#*:;])", line):
                sense_index += 1
                continue
            if not re.match(r"^#+[:*]", line):
                continue
            for body in _template_bodies(line):
                fields = _split_template_parameters(body)
                if not fields:
                    continue
                name = fields[0].strip().lower()
                positional = [field for field in fields[1:] if "=" not in field]
                named = {
                    key.strip().lower(): value.strip()
                    for field in fields[1:] if "=" in field
                    for key, value in [field.split("=", 1)]
                }
                example = ""
                source_url = ""
                attribution = "Wiktionary contributors"
                license_name = "CC BY-SA 4.0 / GFDL 1.1+"
                if name in {"ux", "uxi", "usex"} and len(positional) >= 2:
                    if positional[0].strip().lower() == "en":
                        example = positional[1]
                else:
                    # Quotation templates can reproduce third-party text with
                    # separate rights, so only collect explicit usage examples.
                    continue
                example = _plain_example_text(example)
                if example:
                    yield sense_index, example, source_url or revision_url, attribution, license_name


def wiktionary_revision_url(page_title: str, revision_id: int) -> str:
    """Return a permanent Wiktionary URL for a page revision."""
    return "https://en.wiktionary.org/w/index.php?" + urlencode({
        "title": page_title, "oldid": revision_id,
    })


def load_stanza_pipeline():
    try:
        import stanza
        from stanza.resources.common import DEFAULT_MODEL_DIR
    except ModuleNotFoundError as error:
        raise SystemExit(
            "Stanza is required. Install the project environment, then run "
            "`python -c \"import stanza; stanza.download('en')\"`."
        ) from error
    resources_dir = Path(os.environ.get("STANZA_RESOURCES_DIR", DEFAULT_MODEL_DIR))
    if not (resources_dir / "en").exists():
        raise SystemExit(
            f"English Stanza resources are missing from {resources_dir}. Run "
            "`python -c \"import stanza; stanza.download('en')\"`."
        )
    return stanza.Pipeline(
        "en", processors="tokenize,pos,lemma,depparse", dir=str(resources_dir),
        use_gpu=False, verbose=False,
    )


def load_spacy_pipeline():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"torch\.jit\.script is deprecated.*",
            category=FutureWarning,
            module=r"torch\.jit\._script",
        )
        try:
            import spacy
        except ModuleNotFoundError as error:
            raise SystemExit(
                "spaCy is required for the second parser check. Install spaCy and its "
                "en_core_web_trf model in the project environment."
            ) from error
        try:
            return spacy.load("en_core_web_trf")
        except OSError as error:
            raise SystemExit(
                "spaCy model en_core_web_trf is missing. Install it with "
                "`python -m spacy download en_core_web_trf`."
            ) from error


def has_target_vpc(pipeline, sentence: str, pv: str) -> bool:
    """Return whether Stanza finds the target PV as a compound:prt dependency."""
    verb_lemma, particle_lemma = pv.split()
    for parsed_sentence in pipeline(sentence).sentences:
        words_by_id = {word.id: word for word in parsed_sentence.words}
        for particle in parsed_sentence.words:
            if particle.deprel != "compound:prt" or particle.lemma.lower() != particle_lemma:
                continue
            verb = words_by_id.get(particle.head)
            if verb and verb.lemma.lower() == verb_lemma:
                return True
    return False


def has_target_vpc_spacy(pipeline, sentence: str, pv: str) -> bool:
    """Return whether spaCy finds the target PV as a particle dependency."""
    verb_lemma, particle_lemma = pv.split()
    doc = pipeline(sentence)
    return any(
        token.dep_ == "prt"
        and token.lemma_.lower() == particle_lemma
        and token.head.lemma_.lower() == verb_lemma
        for token in doc
    )


def pages(titles: list[str]):
    """Retrieve current revision metadata and wikitext in API-sized batches."""
    for start in range(0, len(titles), BATCH_SIZE):
        payload = api_get({
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "prop": "revisions",
            "titles": "|".join(titles[start:start + BATCH_SIZE]),
            "rvslots": "main",
            "rvprop": "ids|timestamp|content",
        })
        yield from payload["query"]["pages"]


def is_two_word_form(title: str) -> bool:
    return len(title.split()) == 2 and all(part.isalpha() for part in title.split())


def extract(
    out_name: Path = DEFAULT_OUT_NAME,
    limit: int | None = None,
) -> None:
    output_base = out_name.with_suffix("") if out_name.suffix.lower() == ".csv" else out_name
    pvs_output = output_base.with_name(f"{output_base.name}_pvs.csv")
    sentences_output = output_base.with_name(f"{output_base.name}_sentences.csv")
    retrieved_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    titles = category_members(limit)
    stanza_pipeline = load_stanza_pipeline()
    spacy_pipeline = load_spacy_pipeline()
    records = []
    inventory_records = []
    for page in pages(titles):
        if page.get("missing") or not is_two_word_form(page["title"]):
            continue
        revisions = page.get("revisions", [])
        if not revisions:
            continue
        revision = revisions[0]
        wikitext = revision.get("slots", {}).get("main", {}).get("content", "")
        sense_count = english_verb_sense_count(wikitext)
        if sense_count >= 2:
            revision_id = revision["revid"]
            revision_date = revision.get("timestamp", "")
            inventory_records.append({
                "pv": page["title"].lower(),
                "sense_count": sense_count,
                "source_url": wiktionary_revision_url(page["title"], revision_id),
                "revision_id": revision_id,
                "revision_date": revision_date,
                "retrieved_at": retrieved_at,
            })
            for sense_index, sentence, source_url, attribution, license_name in english_verb_examples(
                wikitext, page["title"], revision_id
            ):
                stanza_match = has_target_vpc(stanza_pipeline, sentence, page["title"].lower())
                spacy_match = has_target_vpc_spacy(spacy_pipeline, sentence, page["title"].lower())
                stanza_result = "y" if stanza_match else "n"
                spacy_result = "y" if spacy_match else "n"
                print(
                    f"VPC checks [{page['title']}] Stanza={stanza_result} "
                    f"spaCy={spacy_result}: {sentence}",
                    flush=True,
                )
                records.append({
                    "pv": page["title"].lower(),
                    "sense_index": sense_index,
                    "sentence": sentence,
                    "source_url": source_url,
                    "revision_id": revision_id,
                    "revision_date": revision_date,
                    "attribution": attribution,
                    "license": license_name,
                    "vpc_stanza": stanza_result,
                    "vpc_spacy": spacy_result,
                    "retrieved_at": retrieved_at,
                })
    records.sort(key=lambda record: (record["pv"], record["sense_index"], record["sentence"]))
    inventory_records.sort(key=lambda record: record["pv"])
    with sentences_output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "pv", "sense_index", "sentence", "vpc_stanza", "vpc_spacy",
            "source_url", "revision_id", "revision_date", "attribution", "license",
            "retrieved_at",
        ])
        writer.writeheader()
        writer.writerows(records)
    with pvs_output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "pv", "sense_count", "source_url", "revision_id", "revision_date", "retrieved_at",
        ])
        writer.writeheader()
        writer.writerows(inventory_records)
    scope = "limited test" if limit is not None else "full category"
    print(f"Wrote {len(inventory_records)} multi-sense PVs from {scope} to {pvs_output}")
    print(f"Wrote {len(records)} example sentences with dual-parser results from {scope} to {sentences_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-name", type=Path, default=DEFAULT_OUT_NAME,
        help="Output base name; writes <name>_pvs.csv and <name>_sentences.csv.",
    )
    parser.add_argument("--limit", type=int, help="Test on this many category members only.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    extract(args.out_name, args.limit)
