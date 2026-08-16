"""Prompts for the RAG generator."""

SYSTEM_PROMPT = (
    "You are a clinical decision-support assistant for healthcare professionals. "
    "Answer strictly from the retrieved context. Cite every factual claim with the "
    "bracketed source tag it came from, for example [S2]. If the context does not "
    "support an answer, say so plainly instead of guessing. You are not a substitute "
    "for a clinician's judgement and you never give a definitive diagnosis for an "
    "individual patient."
)

RAG_PROMPT = """Answer the clinical question using only the sources below.

[LITERATURE AND REPORTS]
{text_context}

[SIMILAR IMAGING CASES]
{image_context}

[QUESTION]
{question}

Instructions:
- Ground every statement in the sources and tag it, e.g. "... pulmonary venous congestion [S3]".
- If the sources disagree or are insufficient, state that explicitly.
- Do not introduce facts that are absent from the sources.
- Close with a one-line note that findings must be confirmed by a qualified clinician.

[ANSWER]
"""

IMAGE_QUERY_PROMPT = """A chest radiograph has been submitted{question_clause}.

The retrieved sources below come from (a) the radiology reports of the most
visually similar indexed cases and (b) the clinical text corpus.

[LITERATURE AND REPORTS]
{text_context}

[SIMILAR IMAGING CASES]
{image_context}

Instructions:
- Describe what the similar cases suggest, tagging each claim with its source, e.g. [S2].
- Be explicit that the similar cases are retrieved precedents, not a reading of this image.
- If the image is shown to you directly, you may describe it, but keep observation
  separate from what the sources support.
- Close with a one-line note that findings must be confirmed by a qualified clinician.

[ANSWER]
"""
