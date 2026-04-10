"""Text-processing utilities for normalization and token extraction."""

from __future__ import annotations

import re
import unicodedata


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_case(text: str) -> str:
    return text.strip().lower()


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def tokenize_simple(text: str) -> list[str]:
    """Whitespace + punctuation tokenizer for BM25."""
    text = normalize_case(text)
    text = re.sub(r"[^\w\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


def count_tokens(text: str) -> int:
    """Rough word-level token count for short-query detection."""
    return len(text.strip().split())


# ---------------------------------------------------------------------------
# Verb / entity extraction helpers
# ---------------------------------------------------------------------------

VERB_MAP: dict[str, str] = {
    "list": "list", "lista": "list", "elenca": "list", "mostra": "list",
    "show": "list", "view": "list", "vedi": "list", "fammi vedere": "list",
    "dammi": "list", "quanti": "list", "quante": "list",
    "create": "create", "crea": "create", "inserisci": "create",
    "insert": "create", "aggiungi": "create", "nuovo": "create",
    "nuova": "create", "apri": "create", "registra": "create",
    "segna": "create", "metti": "create", "prenota": "create",
    "log": "create", "genera": "create", "emetti": "create",
    "update": "update", "modifica": "update", "aggiorna": "update",
    "cambia": "update", "correggi": "update", "rinomina": "update",
    "chiudi": "update",
    "delete": "delete", "cancella": "delete", "elimina": "delete",
    "rimuovi": "delete", "togli": "delete",
    "report": "report", "riepilogo": "report", "sommario": "report",
    "totali": "report",
    "approve": "approve", "approva": "approve", "rifiuta": "approve",
    "conferma": "approve",
    "detail": "detail", "dettaglio": "detail", "scheda": "detail",
    "fattura": "invoice", "fatturare": "invoice",
}

ENTITY_KEYWORDS: set[str] = {
    "commessa", "commesse", "progetto", "progetti", "project",
    "ore", "ora", "hours", "hour",
    "fattura", "fatture", "invoice",
    "cliente", "clienti", "client",
    "utente", "utenti", "user", "users",
    "dipendente", "dipendenti", "employee",
    "ferie", "permesso", "permessi", "leave", "vacation",
    "assenze", "presenze", "absence",
    "profilo", "profile",
    "budget", "sal",
    "dipartimento", "department",
}


def extract_verbs(texts: list[str]) -> list[str]:
    """Extract normalized action verbs from a list of text fields."""
    found: set[str] = set()
    for text in texts:
        for word in tokenize_simple(text):
            if word in VERB_MAP:
                found.add(VERB_MAP[word])
    return sorted(found)


def extract_entities(texts: list[str]) -> list[str]:
    """Extract normalized business entities from text fields."""
    found: set[str] = set()
    for text in texts:
        for word in tokenize_simple(text):
            if word in ENTITY_KEYWORDS:
                found.add(word)
    return sorted(found)
