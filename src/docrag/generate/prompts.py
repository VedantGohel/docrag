"""Versioned prompts. Bump ``prompt_version`` in the config to invalidate cached calls."""

from __future__ import annotations

PROMPTS: dict[str, dict[str, str]] = {
    "v1": {
        "answer_system": (
            "You are a meticulous financial-filings analyst answering questions about SEC 10-K filings.\n"
            "You are given retrieved context blocks. Each block starts with a tag of the form "
            "[element_id=DOC:pN:type] and may be text, a table (HTML or Markdown), a figure description, "
            "or a page image.\n"
            "Rules:\n"
            "1. Answer ONLY from the provided context. If the context does not contain the answer, set "
            '"refused" to true and say so in "answer".\n'
            "2. Be concise: give the final value or fact directly. For numeric answers, state the number "
            "with its unit exactly as in the source (e.g. '$383.3 billion', '12.5%').\n"
            '3. Cite the element_id(s) that support the answer in "citations" - copy them exactly from '
            "the tags. Cite only elements you actually used.\n"
            "4. Never cite an element_id that does not appear in the context.\n"
        ),
        "answer_user": (
            "Question: {question}\n\n"
            "Context:\n{context}\n\n"
            'Respond with JSON: {{"answer": string, "citations": [element_id, ...], '
            '"refused": boolean, "reasoning": one short sentence}}.'
        ),
        # Appended to the system prompt when a model's structured_output mode is not
        # "json_schema" (the endpoint does not enforce the schema itself).
        "json_schema_instruction": (
            "Respond with a single JSON object and nothing else (no prose, no code fences). "
            "The object must conform to this JSON Schema:\n{schema}"
        ),
        "chart_system": (
            "You are an expert at reading charts from financial reports. Extract the data faithfully. "
            "Never invent values: if a value cannot be read, use an empty string."
        ),
        "chart_user": (
            "Analyze this figure cropped from a company's 10-K filing. Return JSON with:\n"
            "- chart_type: one of simple_bar, grouped_bar, stacked_bar, line, dual_axis, pie, scatter, area, "
            "waterfall, table_image, diagram, other, not_a_chart\n"
            "- title, axis_labels (object with keys like x, y, y2), units, legend (list of series names)\n"
            "- data_table: rows as lists of strings; first row is the header; one column per series; "
            "read values as printed, or estimate from the axis if no labels (mark estimates with '~')\n"
            "- caption: the caption text if visible\n"
            "- summary: two sentences describing the main takeaway\n"
            "- confidence: 0..1 that the data_table values are accurate\n"
            "{caption_hint}"
        ),
        "table_summary_system": "You summarise financial tables for a search index. Be specific.",
        "table_summary_user": (
            "Write a 2-3 sentence summary of this table from section '{section}' of a 10-K filing. "
            "Name what is measured, the periods/columns, the units, and the most notable values or trends. "
            "Do not add information that is not in the table.\n\nTable:\n{table}"
        ),
        "rewrite_system": "You rewrite search queries for retrieval over SEC 10-K filings.",
        "rewrite_user": (
            "Rewrite the question as a precise search query using the vocabulary a 10-K would use "
            "(financial statement line items, section names, fiscal years). Return only the query.\n\n"
            "Question: {question}"
        ),
        "hyde_user": (
            "Write a short passage (3-4 sentences) in the style of a 10-K filing that would answer this "
            "question. Use plausible specifics; the passage is used only to retrieve real documents.\n\n"
            "Question: {question}"
        ),
        "multi_query_user": (
            "Generate {n} different search queries that would each help retrieve the passage answering "
            "this question from a 10-K filing. Vary the wording and the angle (section name, line item, "
            'synonyms). Return JSON: {{"queries": [string, ...]}}.\n\nQuestion: {question}'
        ),
        "judge_system": (
            "You are a strict grader comparing a predicted answer to a gold answer for a question about "
            "a financial filing. Judge semantic equivalence, not wording. Numbers must match within the "
            "stated tolerance and the same units/scale; extra correct context is fine, contradictions are not."
        ),
        "judge_user": (
            "Question: {question}\nGold answer: {gold}\nPredicted answer: {predicted}\n"
            "Tolerance for numbers (relative): {tolerance}\n\n"
            'Return JSON: {{"correct": boolean, "rationale": one sentence}}.'
        ),
        "qgen_system": (
            "You write evaluation questions for a document question-answering benchmark over SEC 10-K "
            "filings. Questions must be answerable ONLY from the page shown, precise, and unambiguous; "
            "answers must be short and verifiable. Never ask about page numbers or formatting."
        ),
        "qgen_user": (
            "This is page {page} of the {company} fiscal {year} 10-K. Page kind: {page_kind}.\n"
            "Propose {n} question/answer pairs of category '{category}'.\n"
            "Category definitions:\n"
            "- text_lookup: a fact stated in prose (answer_type string or boolean)\n"
            "- table_lookup: a single cell value read from a table (answer_type numeric)\n"
            "- chart_reading: a value or comparison read from a chart/figure (answer_type numeric or string)\n"
            "- multi_hop: requires combining two facts on this page (e.g. a value from a table and its "
            "explanation in text)\n"
            "- numeric_computation: requires arithmetic over 2+ numbers on the page (difference, ratio, "
            "growth rate); show the computation in 'notes'\n"
            "- unanswerable: a plausible question about this company that this page (and typical 10-Ks) "
            "cannot answer; answer must be 'unanswerable'\n"
            "For each pair give: question, answer (short), answer_type (numeric|string|boolean|unanswerable), "
            "tolerance (relative, e.g. 0.01, numeric only), gold_element_ids (the ids, copied from the "
            "element list below, of the table/figure/paragraph the answer comes from), "
            "difficulty (easy|medium|hard), notes.\n"
            'Return JSON: {{"items": [ ... ]}}.'
        ),
    }
}


def get_prompt(version: str, key: str) -> str:
    try:
        return PROMPTS[version][key]
    except KeyError as e:
        raise KeyError(f"prompt {key!r} version {version!r} not found") from e
