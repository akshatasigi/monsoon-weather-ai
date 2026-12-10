"""Simple input/output guardrails."""
import re

INJECTION = re.compile(r"ignore (all |the )?(previous|above)( instructions)?|system prompt|jailbreak", re.I)


def check_input(q):
    if not q or not q.strip():
        return "Please type a question."
    if len(q) > 1000:
        return "Question is too long (limit 1000 characters)."
    if INJECTION.search(q):
        return "I can only help with weather and climate questions."
    return None


def finalize(answer, synthetic):
    note = "\n\n_This is a model forecast for study purposes. For warnings, follow IMD (mausam.imd.gov.in)._"
    if synthetic:
        note = "\n\n**DEMO: numbers come from synthetic data and are not real weather.**" + note
    return answer + note
