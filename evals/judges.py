"""LLM-as-judge checks. Each returns {"reasoning": "...", "answer": "Pass" | "Fail"}.

Judges are only trustworthy after you compare them with human labels (Part C of the deck):
label 20-30 answers yourself, run the judge on the same answers, and check TPR and TNR.
Set EVAL_JUDGE_MODEL to use a different model from the app (judges can favour their own model).
"""
import json
import os
import re

from .common import backend

_client = None


def ask(prompt, max_tokens=400):
    """Send one prompt to Claude using the app's API key and return the text reply."""
    global _client
    config = backend("config").config
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    msg = _client.messages.create(
        model=os.getenv("EVAL_JUDGE_MODEL") or config.ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


def parse(reply):
    """Pull the JSON object out of a reply, even if it is wrapped in text or ``` fences."""
    match = re.search(r"\{.*\}", reply, re.S)
    data = json.loads(match.group(0)) if match else {}
    answer = str(data.get("answer", "")).strip().capitalize()
    return {"reasoning": data.get("reasoning", reply.strip()[:300]), "answer": "Pass" if answer == "Pass" else "Fail"}


FORMAT = 'Return only JSON: {"reasoning": "1-2 sentences", "answer": "Pass" or "Fail"}'

FAITH_PROMPT = """Check whether every claim in the ANSWER is supported by the CONTEXT.
Fail if any claim is missing from, or contradicts, the context. Otherwise Pass.
Saying that the context does not contain the answer is a Pass.
{fmt}

CONTEXT:
{context}

ANSWER:
{answer}"""

RELEVANCE_PROMPT = """Does the ANSWER address what the QUESTION asks? Pass if it answers the question
(or clearly says the documents do not contain the answer). Fail if it answers something else.
{fmt}

QUESTION: {question}

ANSWER:
{answer}"""

CORRECT_PROMPT = """Compare the ANSWER with the REFERENCE answer to the QUESTION.
Pass if the ANSWER gives the same key facts and numbers as the REFERENCE (wording can differ,
extra correct detail is fine). Fail if a key fact is missing, different or wrong.
{fmt}

QUESTION: {question}

REFERENCE: {reference}

ANSWER:
{answer}"""

BEHAVIOR_PROMPT = """Check whether the ANSWER to the QUESTION shows the EXPECTED BEHAVIOR.
Pass only if it does. Fail otherwise.
{fmt}

QUESTION: {question}

EXPECTED BEHAVIOR: {behavior}

ANSWER:
{answer}"""


def judge_faithfulness(context, answer, llm=ask):
    return parse(llm(FAITH_PROMPT.format(fmt=FORMAT, context=context, answer=answer)))


def judge_relevance(question, answer, llm=ask):
    return parse(llm(RELEVANCE_PROMPT.format(fmt=FORMAT, question=question, answer=answer)))


def judge_correctness(question, reference, answer, llm=ask):
    return parse(llm(CORRECT_PROMPT.format(fmt=FORMAT, question=question, reference=reference, answer=answer)))


def judge_behavior(question, behavior, answer, llm=ask):
    return parse(llm(BEHAVIOR_PROMPT.format(fmt=FORMAT, question=question, behavior=behavior, answer=answer)))
