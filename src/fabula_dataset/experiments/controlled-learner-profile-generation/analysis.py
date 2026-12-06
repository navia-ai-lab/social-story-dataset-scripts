"""Value distributions for generated learner profile CSVs."""

import io
import json
from collections import Counter

import pandas as pd

from fabula_dataset.types import LearnerProfile, SensoryProfile

NOT_SET = "(not set)"

SCALAR_FIELDS = ["age", "gender", "nationality", "verbalAbility", "functionalWordRange"]
LIST_FIELDS = [
    "communicationModality",
    "primaryLanguage",
    "secondaryLanguage",
    "primaryEnvironment",
    "secondaryEnvironment",
    "interests",
    "reinforcers",
    "preferredFoods",
    "preferredActivities",
]
SENSORY_FIELDS = [f"sensoryProfile.{d}" for d in SensoryProfile.model_fields]
SENSORY_DETAIL_FIELDS = ["sensoryPreferences", "sensoryTriggers"]
PEOPLE_FIELDS = {"familyMembers": "relation", "caregivers": "role"}
JSON_COLUMNS = [
    *LIST_FIELDS,
    *SENSORY_DETAIL_FIELDS,
    *PEOPLE_FIELDS,
    "sensoryProfile",
]


def read_csv(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def parse_profiles(text: str) -> list[dict]:
    """Parse a generated CSV into one dict per profile, decoding the JSON columns."""
    frame = read_csv(text)
    missing = set(LearnerProfile.model_fields) - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")

    records = frame.to_dict(orient="records")
    for row, record in enumerate(records, start=1):
        for column in JSON_COLUMNS:
            try:
                record[column] = json.loads(record[column] or "null")
            except json.JSONDecodeError:
                raise ValueError(f"row {row}: column '{column}' is not valid JSON")
    return records


def field_values(profile: dict, field: str) -> list[str]:
    """The values one profile has for a field. Lists contribute each distinct item once."""
    if field.startswith("sensoryProfile."):
        domain = field.split(".", 1)[1]
        return [(profile.get("sensoryProfile") or {}).get(domain) or NOT_SET]

    if field in SCALAR_FIELDS:
        value = profile.get(field)
        if value is None or value == "":
            return [NOT_SET]
        value = str(value).strip()
        return [value.title() if field == "nationality" else value]

    if field in SENSORY_DETAIL_FIELDS:
        items = [
            item
            for values in (profile.get(field) or {}).values()
            for item in values or []
        ]
    elif field in PEOPLE_FIELDS:
        # Count every person, so two siblings count twice.
        return [p[PEOPLE_FIELDS[field]] for p in profile.get(field) or []] or [NOT_SET]
    else:
        items = profile.get(field) or []

    return sorted({item.strip().casefold() for item in items}) or [NOT_SET]


def distribution(
    profiles: list[dict], field: str, requested: set[str] | None = None
) -> pd.DataFrame:
    """Value counts for a field. `requested` marks the values that were asked for."""
    counts = Counter(v for p in profiles for v in field_values(p, field))
    frame = pd.DataFrame(counts.most_common(), columns=["value", "count"])
    frame["requested"] = frame["value"].str.casefold().isin(requested or set())
    return frame


FIELD_GROUPS = {
    "Demographics": SCALAR_FIELDS[:3],
    "Communication": [*SCALAR_FIELDS[3:], "communicationModality"],
    "Sensory profile": SENSORY_FIELDS,
    "Languages and environments": [
        "primaryLanguage",
        "secondaryLanguage",
        "primaryEnvironment",
        "secondaryEnvironment",
    ],
    "Interests and preferences": [
        "interests",
        "reinforcers",
        "preferredFoods",
        "preferredActivities",
    ],
    "Sensory details": SENSORY_DETAIL_FIELDS,
    "People": list(PEOPLE_FIELDS),
}


def all_fields() -> list[str]:
    return [f for fields in FIELD_GROUPS.values() for f in fields]


def controlled_values(constraints: dict) -> dict[str, str]:
    """Flatten saved constraints into field name -> requested value."""
    flat = {}
    for field, value in constraints.items():
        if field == "sensoryProfile":
            flat.update({f"sensoryProfile.{k}": v for k, v in value.items()})
        elif isinstance(value, list):
            flat[field] = ", ".join(value)
        else:
            flat[field] = str(value)
    return flat


def requested_items(field: str, constraints: dict) -> set[str]:
    """The requested value(s) for a controlled field, lowercased."""
    if field.startswith("sensoryProfile."):
        expected = [constraints["sensoryProfile"][field.split(".", 1)[1]]]
    else:
        value = constraints[field]
        expected = value if isinstance(value, list) else [str(value)]
    return {v.strip().casefold() for v in expected}


def matches_request(profile: dict, field: str, constraints: dict) -> bool:
    actual = {v.casefold() for v in field_values(profile, field)}
    return actual == requested_items(field, constraints)


def compliance(
    accepted: list[dict], rejected: list[dict], constraints: dict
) -> pd.DataFrame:
    """How often the LLM respected each fixed value, before rejected profiles were dropped."""
    generated = accepted + rejected
    rows = []
    for field, requested in controlled_values(constraints).items():
        followed = sum(matches_request(p, field, constraints) for p in generated)
        rows.append(
            {
                "field": field,
                "requested": requested,
                "followed": f"{followed} / {len(generated)}",
                "compliance %": round(100 * followed / len(generated), 1),
            }
        )
    return pd.DataFrame(rows)


def diversity_summary(profiles: list[dict], fields: list[str]) -> pd.DataFrame:
    rows = []
    for field in fields:
        counts = distribution(profiles, field)
        top = counts.iloc[0]
        rows.append(
            {
                "field": field,
                "unique values": len(counts),
                "most common": top["value"],
                "share of most common %": round(
                    100 * top["count"] / counts["count"].sum(), 1
                ),
            }
        )
    return pd.DataFrame(rows)
