"""Shared helpers for synthetic data generation (seeded, reproducible)."""
from __future__ import annotations

import json
import random
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from mnemis.config import get_settings

REF_DATE = datetime(2025, 9, 1, tzinfo=UTC)  # "today" for all generated data and evals

FIRST = ["Maya", "Priya", "James", "Elena", "Marcus", "Aisha", "David", "Sofia", "Kenji", "Olivia", "Rahul",
         "Grace", "Diego", "Hannah", "Omar", "Chloe", "Nathan", "Leila", "Victor", "Ingrid", "Samuel", "Mei",
         "Andre", "Fatima", "Lucas", "Nora", "Tomas", "Zara", "Ethan", "Camila", "Isaac", "Yuki", "Gabriel",
         "Amara", "Owen", "Rosa", "Felix", "Noor", "Henry", "Lucia", "Arjun", "Clara", "Mateo", "Esther",
         "Daniel", "Ruth", "Kwame", "Ava", "Liam", "Sana"]
LAST = ["Chen", "Shah", "Okafor", "Rossi", "Johnson", "Haddad", "Kim", "Martinez", "Tanaka", "Walsh", "Patel",
        "Nguyen", "Garcia", "Becker", "Ali", "Dubois", "Cohen", "Moreau", "Novak", "Lindqvist", "Adeyemi",
        "Park", "Silva", "Kowalski", "Murphy", "Ibrahim", "Fischer", "Reyes", "Sato", "Brennan", "Mendes",
        "Larsen", "Hughes", "Yilmaz", "Costa", "Russo", "Iyer", "Schmidt", "Owens", "Barros"]
STATES = ["CA", "NY", "TX", "FL", "WA", "IL", "MA", "CO", "NJ", "GA", "NC", "AZ", "OR", "NV", "PA", "VA"]
OCCUPATIONS = ["software engineer", "physician", "attorney", "small business owner", "teacher", "product manager",
               "dentist", "architect", "nurse practitioner", "sales director", "professor", "pharmacist",
               "real estate developer", "data scientist", "financial analyst", "veterinarian", "pilot",
               "marketing executive", "civil engineer", "restaurant owner"]
EMPLOYERS = ["Northwind Labs", "Apex Health", "Blue Harbor Bank", "Cedar Systems", "Orbital Dynamics",
             "Summit Retail", "Granite Energy", "Lumen Biotech", "Harborview Medical", "Quantum Freight"]
TICKERS = ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "JPM", "UNH", "XOM", "LLY", "AVGO"]
ASSET_CLASSES = ["us_equity", "intl_equity", "bonds", "cash", "real_estate", "alternatives"]
TARGETS = {
    "conservative": {"us_equity": .25, "intl_equity": .10, "bonds": .50, "cash": .10, "real_estate": .05, "alternatives": 0},
    "moderate": {"us_equity": .40, "intl_equity": .15, "bonds": .30, "cash": .05, "real_estate": .05, "alternatives": .05},
    "aggressive": {"us_equity": .55, "intl_equity": .20, "bonds": .10, "cash": .02, "real_estate": .05, "alternatives": .08},
}


def rng(seed: int = 7) -> random.Random:
    return random.Random(seed)


def out_dir() -> Path:
    d = get_settings().generated_dir
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_jsonl(name: str, rows: list[dict]) -> Path:
    p = out_dir() / name
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"wrote {len(rows)} rows -> {p}")
    return p


def read_jsonl(name: str) -> list[dict]:
    p = out_dir() / name
    if not p.exists():
        raise SystemExit(f"{p} not found -- run the generator that produces it first")
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def rand_date(r: random.Random, start: datetime, end: datetime) -> datetime:
    return start + timedelta(seconds=r.randint(0, int((end - start).total_seconds())))


def money(x: float) -> str:
    return f"${x:,.0f}"


def iso(d: datetime | date) -> str:
    return d.strftime("%Y-%m-%d")
