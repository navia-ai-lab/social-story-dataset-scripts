"""LLM checks used to prune story-target x setting x partner seed combinations.

Stage 1 checks three kinds of pairs (target x setting, target x partner, setting x partner).
Stage 2 checks the surviving triples. Every check is batched: one prompt holds a shared header
(what is being judged, plus the fixed side of the pair) and a numbered list of items.
"""

from collections.abc import Hashable
from typing import Literal

from pydantic import BaseModel, Field

from fabula_dataset.scripts.social_stories.create_scenarios.types import (
    StoryTarget,
    Taxonomy,
)
from fabula_dataset.wrapper import call_llm

LLMModel = Literal["gemini", "openrouter-gemini", "fanar-gemini"]
Verdict = Literal["valid", "needs_review", "invalid"]
Issue = Literal[
    "plausibility", "target_fit", "partner_role", "age", "safety", "cultural"
]


class ItemVerdict(BaseModel):
    item_id: str = Field(description="The item_id exactly as given in the list.")
    # Field order matters: issues and reason are written before the verdict.
    issues: list[Issue] = Field(
        default_factory=list, description="Criteria this item fails. Empty if none."
    )
    reason: str = Field(description="One short sentence explaining the verdict.")
    verdict: Verdict


class BatchVerdicts(BaseModel):
    results: list[ItemVerdict] = Field(
        description="Exactly one result per item_id in the list."
    )


# --------------------------------------------------------------------------- prompts
# These are plain strings, never passed through str.format: target names and settings contain
# literal placeholders such as {transport}.

CONTEXT = """\
You are an experienced speech-language therapist helping build a dataset of social stories for
autistic children and teenagers aged 3-17.

Every story is built from a SEED with three parts:
- STORY TARGET: the skill or situation the story teaches,
- SETTING: where the story takes place,
- PARTNER: the main other person in the story.

Seeds are later expanded into concrete scenarios and then personalised to one child's profile
(family, caregivers, languages, culture, communication method, sensory needs).
"""

GENERAL_RULES = """\
## Always
- Judge each item on its own. Many items in a list can be valid, or none.
- Text in braces, such as {transport}, {celebration} or {place_of_worship}, is a placeholder that
  is filled from the child's profile later. Treat it as a valid generic value. Anything involving
  {place_of_worship} must make sense at a place of worship of any faith.
- Nothing may require a particular religion, country, holiday, food or custom (issue: cultural).

## Do NOT mark an item invalid because
- it is uncommon but still plausible on an ordinary day,
- the child may be non-speaking (gesture, pictures and AAC count as communication),
- details are missing (the scenario step adds them).

## Verdicts
- "valid": works well.
- "needs_review": plausible and useful, but sensitive or borderline. A therapist should check it.
- "invalid": does not work in a way rewording cannot fix.

Return exactly one result per item_id, using the item_id exactly as given. Keep each reason to one
short sentence.
"""

SAFETY_RULES = """\
## Safety (issue: safety)
- Toileting, bathing, dressing and other intimate care: only parents, other close family who
  normally care for the child, nannies/domestic helpers, or doctors/nurses in a medical setting.
- Never model a child going somewhere alone with, or following instructions from, an unknown adult.
  A story teaching the child how to respond safely to a stranger is acceptable, as "needs_review".
- Body safety, emergencies, puberty and deception are always at least "needs_review".
"""

TARGET_SETTING_TASK = """\
## Task: story target x SETTING
For the story target below, judge each SETTING: can this target be the MAIN POINT of a believable
scene that takes place in that setting, for children somewhere in the target's age range?
The scene must happen in the setting, not just mention it.

Criteria:
- plausibility: the situation realistically happens in this setting.
- target_fit: the target is the main point of the scene, not a side detail.
- age: the setting does not fit any part of the age range.

Examples: "Brushing my teeth" at a restaurant: invalid. "Asking for help" at a restaurant: valid.
"Tests and exams" at a hospital: invalid. "Waiting" at an airport: valid.
"""

TARGET_PARTNER_TASK = """\
## Task: story target x PARTNER
For the story target below, judge each PARTNER: can this person naturally play an active role in
a story about this target (someone the child interacts with, learns from, is helped by, or
practises the skill with)? Ignore the setting; assume any suitable one.

Criteria:
- partner_role: the person has a natural, active role in this target.
- safety: see the safety rules.
- age: the partner does not fit any part of the age range.

Examples: "Taking turns in games" with a driver: invalid. With a cousin: valid.
"Bath or shower time" with a neighbour: invalid. With a mother: valid.
"Talking to people I do not know" with a stranger: needs_review.
"""

SETTING_PARTNER_TASK = """\
## Task: SETTING x PARTNER
For the setting below, judge each PARTNER: would this person plausibly be with the child, or meet
the child, in this setting on an ordinary occasion? Ignore the story target.

Criteria:
- plausibility: the person is realistically present in this setting.

Examples: a teacher at an airport: invalid. A shopkeeper at home: invalid. A driver in a vehicle:
valid. A guest at home: valid. A therapist in a classroom: valid (in-class support).
"""

TRIPLE_TASK = """\
## Task: full seed check
For the story target below, each item is a SETTING + PARTNER combination. Every pair inside it has
already passed a separate check. Judge whether the combination as a whole can produce a natural,
useful social story where the target is the main point of the scene.

Criteria:
- plausibility: the whole situation realistically happens.
- target_fit: the target can be the main point of this scene.
- partner_role: the partner has a natural, active role in this scene.
- age: the combination does not fit any part of the age range.
- safety and cultural: see the rules.

Look especially for problems that only appear when all three parts are combined, e.g. intimate care
in someone else's home, or a partner who fits the setting and the target separately but not both.
"""


def target_notes(target: StoryTarget, taxonomy: Taxonomy) -> str | None:
    """Target notes plus the notes of its situation domain (which hold group-wide rules)."""
    notes = [target.notes] if target.notes else []
    for domain in taxonomy.situation_domains:
        if domain.id == target.situation_domain and domain.notes:
            notes.append(domain.notes)
    return " ".join(notes) or None


def describe_target(target: StoryTarget, taxonomy: Taxonomy) -> str:
    skills_by_id = {s.id: s.name for s in taxonomy.assessment_skills}
    skill_ids = target.assessment_skills.core + target.assessment_skills.supporting
    skills = "; ".join(skills_by_id[i] for i in skill_ids if i in skills_by_id)
    return (
        "## Story target\n"
        f"- Name: {target.name}\n"
        f"- Group: {target.group}\n"
        f"- Age range: {target.min_age}-{target.max_age}\n"
        f"- Skills it teaches: {skills or 'not specified'}\n"
        f"- Notes: {target_notes(target, taxonomy) or 'none'}\n"
    )


def build_header(task: str, fixed: str, with_safety: bool) -> str:
    parts = [CONTEXT, task]
    if with_safety:
        parts.append(SAFETY_RULES)
    parts += [GENERAL_RULES, fixed]
    return "\n".join(parts)


# --------------------------------------------------------------------------- batch runner


def check_batch[K: Hashable](
    header: str,
    items: list[tuple[K, str]],
    item_label: str,
    model: LLMModel,
    attempts: int = 3,
) -> dict[K, ItemVerdict]:
    """Ask the LLM for one verdict per item. Items missing from a response are re-asked.

    Returns verdicts for the items that got one; the rest are left for a later (resumed) run.
    """
    pending = {str(i + 1): (key, text) for i, (key, text) in enumerate(items)}
    found: dict[K, ItemVerdict] = {}
    for attempt in range(attempts):
        if not pending:
            break
        lines = "\n".join(
            f"- item_id: {item_id} | {item_label}: {text}"
            for item_id, (_, text) in pending.items()
        )
        prompt = f"{header}\n## Items to judge\n{lines}\n"
        try:
            response = call_llm(prompt, model, BatchVerdicts)
        except Exception as e:  # bad JSON, network errors, etc.
            print(f"  attempt {attempt + 1}/{attempts} failed: {type(e).__name__}: {e}")
            continue
        if not isinstance(response, BatchVerdicts):
            print(f"  attempt {attempt + 1}/{attempts} returned no usable response")
            continue
        for result in response.results:
            entry = pending.pop(result.item_id.strip(), None)
            if entry is not None:  # ignores invented and duplicate ids
                found[entry[0]] = result
    if pending:
        print(f"  {len(pending)} item(s) still without a verdict after {attempts} attempts")
    return found
