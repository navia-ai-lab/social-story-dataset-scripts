"""Generate a scenario (and the request that asks for it) for every validated seed.

Variety is controlled in code, not left to the model: each seed gets a request style, an opening
style and sometimes a trigger hint, picked by a random generator seeded with the seed id (so the
choice is reproducible and survives resumed runs). Every response is validated and failures are
retried with the problems fed back to the model. Checks:
  request:  no placeholders, gender words or ages, no description of the child's own traits
            (communication, sensory needs; those come from the profile), per-style word limit
  scenario: only the placeholders allowed for this seed ({partner_name} only for family/caregiver
            partners, {emergency_number} only for emergency targets, never {child_name}), required
            placeholders present, no banned stock phrases
  both:     seed labels listing alternatives ("doctor or nurse") are not copied word for word

Example:
  python -m fabula_dataset.scripts.social_stories.create_scenarios.generate_scenarios --limit 40
"""

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from pydantic import BaseModel, Field

from fabula_dataset.scripts.social_stories.create_scenarios.seed_checks import (
    LLMModel,
    target_notes,
)
from fabula_dataset.scripts.social_stories.create_scenarios.types import (
    Scenario,
    Seed,
    StoryTarget,
    Taxonomy,
)
from fabula_dataset.scripts.social_stories.create_scenarios.utils import load_taxonomy
from fabula_dataset.utils import load_jsonl
from fabula_dataset.wrapper import call_llm

SEEDS_PATH = Path("datasets/scenario_seeds.jsonl")
TAXONOMY_PATH = Path("datasets/skill_taxonomy.yaml")
OUT_PATH = Path("output/scenarios_v2.jsonl")
ATTEMPTS = 4

# ----------------------------------------------------------------------------- placeholders

PLACE_OF_WORSHIP = "{place_of_worship}"
PARTNER_NAME = "{partner_name}"
EMERGENCY_NUMBER = "{emergency_number}"
# Always allowed in scenario_prompt. The child is always "the child" (no {child_name}): the story
# writer knows the name from the profile. {place_of_worship}, {partner_name} and
# {emergency_number} depend on the seed.
BASE_SLOTS = {
    "{greeting}": "how people greet each other",
    "{family_meal}": "a specific meal or dish",
    "{snack}": "a specific snack or treat",
    "{celebration}": "a celebration or festival (birthday, wedding, national day, ...)",
    "{transport}": "a way of travelling",
}
PLACE_OF_WORSHIP_DESC = "a place of worship"
EMERGENCY_NUMBER_DESC = (
    "the local emergency number. Only for a genuine emergency (someone hurt, lost, fire, danger), "
    "never for everyday conflicts or discomfort"
)
# Targets where calling emergency services can be part of the right answer.
EMERGENCY_TARGETS = {
    "ST-SAF-01",  # If I get lost
    "ST-SAF-03",  # Talking to people I do not know
    "ST-SAF-05",  # Fire drills and emergencies
}
# Partners the learner profile can name (familyMembers / caregivers). Others are referred to by role.
NAMEABLE_PARTNERS = {
    "mother",
    "father",
    "sibling",
    "grandparent",
    "aunt or uncle",
    "cousin",
    "nanny or domestic helper",
}
SLOT_RE = re.compile(r"\{[^{}]*\}")

# ----------------------------------------------------------------------------- variety

@dataclass(frozen=True)
class RequestStyle:
    name: str
    instruction: str
    weight: float
    max_words: int
    min_age: int = 0  # only used when the seed's whole age range is at least this old


REQUEST_STYLES = [
    RequestStyle(
        "parent_brief", "A parent, brief and casual: one or two short sentences.", 3, 30
    ),
    RequestStyle(
        "parent_incident",
        "A parent describing something that happened recently, then asking for help with it.",
        2,
        70,
    ),
    RequestStyle(
        "parent_background",
        "A parent who first gives a little background on the situation (why it is coming up, "
        "what usually happens there), then makes the request.",
        2,
        70,
    ),
    RequestStyle(
        "therapist",
        "A speech-language or occupational therapist writing professionally and naming the skill "
        "or goal they are working on.",
        2,
        70,
    ),
    RequestStyle(
        "teacher",
        "A teacher or school support worker asking for a story to use with a student.",
        1.5,
        60,
    ),
    RequestStyle(
        "caregiver",
        "A nanny or other caregiver writing in simple, slightly informal English.",
        1,
        50,
    ),
    RequestStyle(
        "relative",
        "A grandparent, aunt or uncle who sometimes looks after the child.",
        1,
        50,
    ),
    RequestStyle(
        "terse",
        "A very short, informal message typed quickly on a phone: no greeting, possibly not full "
        "sentences.",
        1.5,
        20,
    ),
    RequestStyle(
        "second_language",
        "A parent whose English is a second language: the meaning is clear, the grammar is simple "
        "and slightly non-standard.",
        1.5,
        50,
    ),
    RequestStyle(
        "self",
        'The young person themself, writing in the first person ("I"), asking for a story to help '
        "them.",
        1.5,
        40,
        min_age=10,
    ),
]
# Slack over a style's max_words before a request is rejected (counts are approximate anyway).
WORD_LIMIT_SLACK = 5

OPENINGS = [
    "Begin with what the child is doing just before the hard moment.",
    "Begin with the time of day or the part of the routine.",
    "Begin with something the partner says or does.",
    "Begin with how the place looks, sounds or feels.",
    "Begin with the reason they are in this place.",
    "Begin with the hard moment itself, then fill in the situation.",
]
TRIGGER_PROBABILITY = 0.6  # otherwise the model picks the hard moment itself

# Stock phrases from the first run (each appeared in hundreds to thousands of scenarios).
BANNED_SCENARIO_PHRASES = [
    "it can be hard",
    "it can be challenging",
    "it can be difficult",
    "can feel overwhelming",
    "this helps",
]
BANNED_REQUEST_STARTS = ["my child gets"]
GENDER_OR_AGE_RE = re.compile(
    r"\b(son|daughter|boy|girl|year[- ]old|\d+\s*(?:yo|y/o|yrs?|years?))\b", re.IGNORECASE
)
# Statements about the child's own traits, which must come from the profile only. Deliberately
# narrow, matching descriptions ("communicates well using...", "is non-verbal", "uses an AAC
# device") but not goals ("help them communicate", "learn to use pictures") or topics
# ("non-verbal cues", which the body-language targets are about).
CHILD_TRAIT_RE = re.compile(
    r"\b(non-?verbal(?![\w\s,]{0,40}?\b(?:cues?|clues?|signals?|signs?|communication|language|hints?|messages?|gestures?|expressions?|body))"
    r"|non-?speaking|minimally verbal|pre-?verbal"
    r"|communicates (?:well|mostly|mainly|only|using|through|by)"
    r"|(?:speaks|talks) (?:only )?in (?:single words|short|full|simple)"
    r"|uses (?:an? |their )?(?:aac|pecs|communication (?:device|app|board)|sign language|picture cards?)"
    r"|sensory (?:seeking|avoidant|sensitiv\w*|processing)|(?:over|under)-?sensitive)\b",
    re.IGNORECASE,
)



@dataclass(frozen=True)
class Plan:
    """Everything decided for one seed before calling the model."""

    seed: Seed
    target: StoryTarget
    request_style: RequestStyle
    opening: str
    trigger: str | None
    allowed_slots: dict[str, str]
    required_slots: set[str]
    partner_nameable: bool
    # Seed labels listing alternatives ("doctor or nurse"): must not be copied word for word.
    alternative_labels: tuple[str, ...]


def alternative_labels(seed: Seed) -> tuple[str, ...]:
    labels = [seed.setting, seed.partner or ""]
    return tuple(
        label.lower() for label in labels if " or " in label or " / " in label
    )


def make_plan(
    seed: Seed, target: StoryTarget, triggers: list[str], place_of_worship: bool
) -> Plan:
    rng = random.Random(seed.id)  # deterministic per seed
    styles = [s for s in REQUEST_STYLES if seed.min_age >= s.min_age]
    style = rng.choices(styles, weights=[s.weight for s in styles])[0]
    opening = rng.choice(OPENINGS)
    trigger = rng.choice(triggers) if triggers and rng.random() < TRIGGER_PROBABILITY else None

    allowed = dict(BASE_SLOTS)
    if place_of_worship:
        allowed[PLACE_OF_WORSHIP] = PLACE_OF_WORSHIP_DESC
    if target.id in EMERGENCY_TARGETS:
        allowed[EMERGENCY_NUMBER] = EMERGENCY_NUMBER_DESC
    nameable = (seed.partner or "") in NAMEABLE_PARTNERS
    if nameable:
        allowed[PARTNER_NAME] = "the partner's name"
    # Placeholders already in the seed (e.g. "vehicle ({transport})") must stay in the scenario.
    required = set(SLOT_RE.findall(f"{target.name} {seed.setting}")) & set(allowed)
    return Plan(
        seed,
        target,
        style,
        opening,
        trigger,
        allowed,
        required,
        nameable,
        alternative_labels(seed),
    )


# ----------------------------------------------------------------------------- prompt

SEED_TO_SCENARIO_PROMPT = """\
You are an experienced speech-language therapist helping build a dataset of social stories for
autistic children and teenagers aged 3-17.

Every story is built from a SEED with three parts:
- STORY TARGET: the skill or situation the story teaches,
- SETTING: where the story takes place,
- PARTNER: the main other person in the story.

Turn the seed below into ONE concrete SCENARIO, plus the REQUEST a real person might have typed to
ask for it. A later step combines the scenario with one child's profile (name, age, gender, family,
languages, culture, communication method, sensory needs, interests) and writes a personalised
story. The same scenario will be used for children of ANY age in the range and ANY gender, so
neither text may assume them.

## Seed
- Story target: {target_name}
- Group: {group}
- Skills it teaches: {skills}
- Age range: {min_age}-{max_age}
- Setting: {setting}
- Partner: {partner}
- Notes: {notes}
- Review note: {review_reason}

## 1. request
The message someone types to ask for this story.
- Who is writing and how: {request_style}
- Length: at most {max_words} words.
- Refer to the child without gender or age ("my child", "my kid", "our student", "this learner",
  or "I" if the young person is writing). Never "son", "daughter", "boy", "girl", or an age.
- Do not describe the child's own traits: how they communicate or how much they speak (e.g.
  "communicates well using short sentences", "is non-verbal", "uses an AAC device"), their sensory
  needs, their diagnosis or their interests. Those come from the child's profile, and the same
  request is used for children who differ in all of them. Describe the situation and what is hard
  about it instead.
- Write it the way that person really would. Do not start with "My child gets", and do not use the
  formula "Can you write a story about ...?". Ask in your own words (or just describe the need).
- It must clearly be about this story target, setting and partner, described loosely as a real
  person would.
- No placeholders: nothing in braces.

## 2. scenario_prompt
3-5 sentences for the story writer covering:
- what is happening, where, and who is there,
- the moment that is hard for the child,
- what the child can do, phrased positively, with more than one option where possible,
- why it helps, or how the partner might think or feel (a perspective the story should include).
  Keep this realistic and simple. If the partner is being dishonest, unkind or unfair, do not guess
  at hidden motives or excuse them; say what the child can notice and why their response keeps
  them safe, fair or comfortable.
{trigger_line}
- Opening: {opening}
Always call the child "the child" (never a name or a placeholder) and use "they" for them. The
story target must be the main point of the scene, and the setting and partner must play a real role
in it.
{alternatives_line}
Vary your wording. Do not use these stock phrases: "It can be hard", "It can be challenging",
"It can be difficult", "can feel overwhelming", "This helps".

## 3. review_flags
Short notes for a therapist about anything in THIS scenario that is sensitive or uncertain (body
safety, intimate care, emergencies, puberty, strangers, or the review note above). Only flag actual
concerns. Never write a flag saying that something does not apply or is not needed; if there is
nothing to flag, return an empty list.

## Placeholders (scenario_prompt only)
Details that depend on the child's culture, country, religion or family are written as placeholders
in braces and filled from the profile later. You may use ONLY these, written exactly as shown:
{allowed_slots}
{required_line}
{partner_rule}
Never put anything else in braces and never invent new placeholders.

## Rules
- Neutral by default: no named religions, countries, holidays, currencies, brands, weather or
  seasons, and no culture-specific foods or customs, except through placeholders.
- Avoid assuming a Western household. Extended families, domestic helpers or nannies, shared
  bedrooms, multilingual homes, and travelling by car, minibus or on foot are all normal.
- Never make eye contact, speaking out loud, or "calming down quickly" a requirement. Gesture,
  pictures and AAC count as communication. Describe what the child CAN do, not what they must not do.
- Fit the whole age range: no situations only a toddler or only a teenager would face, unless the
  range is that narrow.
- Safety: never show the child going somewhere alone with, or obeying, an unknown adult. Intimate
  care only with parents, close family who normally care for the child, nannies, or medical staff.
- Describe the situation only. Do not write the story itself, a title, or dialogue longer than one
  short line.
"""


def build_prompt(plan: Plan, taxonomy: Taxonomy, skill_names: dict[str, str]) -> str:
    seed, target = plan.seed, plan.target
    skill_ids = target.assessment_skills.core + target.assessment_skills.supporting
    # Examples must not copy labels that list alternatives ("doctor or nurse"), which are rejected.
    example_role = re.split(r" or | / ", seed.partner or "")[0]
    if not seed.partner:
        partner_rule = ""
    elif plan.partner_nameable:
        partner_rule = (
            f"The partner ({seed.partner}) is named in the profile: refer to them with "
            f'{PARTNER_NAME}, e.g. "their {example_role}, {PARTNER_NAME}".'
        )
    else:
        partner_rule = (
            f"The partner ({seed.partner}) is NOT in the profile, so they have no placeholder: "
            f'refer to them by their role only (e.g. "the {example_role}"). '
            f"Do not use {PARTNER_NAME}."
        )
    required_line = (
        "You MUST use: " + ", ".join(sorted(plan.required_slots)) if plan.required_slots else ""
    )
    trigger_line = (
        f"- If it fits the target naturally, the hard moment can involve: {plan.trigger}."
        if plan.trigger
        else ""
    )
    alternatives_line = (
        "The seed lists alternatives ("
        + "; ".join(f'"{label}"' for label in plan.alternative_labels)
        + "): pick ONE of them and use it consistently in both the request and the scenario. "
        "Never copy the label with \"or\" / \"/\" word for word."
        if plan.alternative_labels
        else ""
    )
    # str.format does not re-parse inserted values, so braces inside them are safe.
    return SEED_TO_SCENARIO_PROMPT.format(
        target_name=target.name,
        group=target.group,
        skills="; ".join(skill_names[s] for s in skill_ids if s in skill_names)
        or "not specified",
        min_age=seed.min_age,
        max_age=seed.max_age,
        setting=seed.setting,
        partner=seed.partner or "none",
        notes=seed.notes or target_notes(target, taxonomy) or "none",
        review_reason=seed.review_reason or "none",
        request_style=plan.request_style.instruction,
        max_words=plan.request_style.max_words,
        trigger_line=trigger_line,
        alternatives_line=alternatives_line,
        opening=plan.opening,
        allowed_slots="\n".join(f"- {k}: {v}" for k, v in plan.allowed_slots.items()),
        required_line=required_line,
        partner_rule=partner_rule,
    )


# ----------------------------------------------------------------------------- generation


# Flags that only say there is nothing to flag ("Focuses on independence; does not address
# puberty, so gender-specific adaptations are not required"). These are dropped rather than
# rejected, since the rest of the response is fine. Real flags often contain the same negations
# inside an instruction ("Ensure eye contact is not required", "...does not involve leaving with
# the stranger"), so a flag is only noise if it has a negation AND no instruction/concern word.
NEGATION_RE = re.compile(
    r"\b(?:not (?:required|needed|necessary|applicable)|no (?:\w+ )?(?:concerns?|issues?|risks?)"
    r"|nothing to flag|does not (?:address|involve|include|require|apply))\b",
    re.IGNORECASE,
)
CONCERN_RE = re.compile(
    r"\b(?:ensure|reinforce|review|avoid|check|verify|careful|caution|must|should|keep|"
    r"emphasi[sz]\w*|safety|safe|risk|boundar\w*|consent|sensitive)\b",
    re.IGNORECASE,
)


def is_non_flag(flag: str) -> bool:
    return bool(NEGATION_RE.search(flag)) and not CONCERN_RE.search(flag)


def clean_flags(flags: list[str]) -> list[str]:
    return [f.strip() for f in flags if f.strip() and not is_non_flag(f)]


class ScenarioResponse(BaseModel):
    request: str
    scenario_prompt: str
    review_flags: list[str] = Field(default_factory=list)


def problems(response: ScenarioResponse, plan: Plan) -> list[str]:
    """Rule violations in a response. Empty list means it is accepted."""
    found: list[str] = []
    request, scenario = response.request.strip(), response.scenario_prompt.strip()
    if not request or not scenario:
        return ["request and scenario_prompt must both be non-empty."]

    if "{" in request or "}" in request:
        found.append("The request contains braces/placeholders; it must contain none.")
    if m := GENDER_OR_AGE_RE.search(request):
        found.append(
            f'The request mentions gender or age ("{m.group(0)}"); refer to the child neutrally.'
        )
    if any(request.lower().startswith(s) for s in BANNED_REQUEST_STARTS):
        found.append('The request starts with "My child gets"; phrase it differently.')
    if m := CHILD_TRAIT_RE.search(request):
        found.append(
            f'The request describes the child\'s own traits ("{m.group(0)}"). Remove anything '
            "about how the child communicates, their sensory needs or diagnosis; describe the "
            "situation instead."
        )
    limit = plan.request_style.max_words
    if (n := len(request.split())) > limit + WORD_LIMIT_SLACK:
        found.append(f"The request has {n} words; it must be at most {limit}.")
    for label in plan.alternative_labels:
        if label in request.lower() or label in scenario.lower():
            found.append(
                f'"{label}" is copied word for word; pick one of the alternatives and use it '
                "consistently."
            )

    slots = set(SLOT_RE.findall(scenario))
    if "{child_name}" in slots:
        found.append('Do not use {child_name}; always write "the child".')
        slots.discard("{child_name}")
    if unknown := slots - set(plan.allowed_slots):
        found.append(
            "scenario_prompt uses placeholders that are not allowed here: "
            + ", ".join(sorted(unknown))
            + ". Use only: "
            + ", ".join(plan.allowed_slots)
            + "."
        )
    if missing := plan.required_slots - slots:
        found.append("scenario_prompt must include: " + ", ".join(sorted(missing)) + ".")
    if scenario.count("{") != scenario.count("}"):
        found.append("scenario_prompt has unbalanced braces.")
    lower = scenario.lower()
    if banned := [p for p in BANNED_SCENARIO_PHRASES if p in lower]:
        found.append(
            "scenario_prompt uses banned stock phrases: "
            + ", ".join(f'"{p}"' for p in banned)
            + ". Rephrase them."
        )
    return found


def generate(prompt: str, plan: Plan, model: LLMModel) -> ScenarioResponse | None:
    feedback = ""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = call_llm(prompt + feedback, model, ScenarioResponse)
        except Exception as e:  # bad JSON, network errors, ...
            print(f"  {plan.seed.id} attempt {attempt}/{ATTEMPTS}: {type(e).__name__}: {e}")
            continue
        if not isinstance(response, ScenarioResponse):
            continue
        issues = problems(response, plan)
        if not issues:
            return response
        print(f"  {plan.seed.id} attempt {attempt}/{ATTEMPTS} rejected: {'; '.join(issues)}")
        feedback = (
            "\n## Your previous answer was rejected\n"
            + "\n".join(f"- {i}" for i in issues)
            + "\nWrite a new answer that fixes these problems and follows every rule above.\n"
        )
    return None


# ----------------------------------------------------------------------------- io


def drop_partial_last_line(path: Path) -> None:
    """Truncate a half-written last line (from a killed run) so appends start on a fresh line."""
    if not path.exists():
        return
    with path.open("rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n") + 1  # 0 if the file has no complete line at all
            print(f"dropping half-written last line in {path} ({len(data) - cut} bytes)")
            f.truncate(cut)


def read_done(path: Path) -> set[str]:
    """Seed ids that already have a scenario."""
    done: set[str] = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["seed_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return done


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--seeds", type=Path, default=SEEDS_PATH)
    parser.add_argument("--taxonomy", type=Path, default=TAXONOMY_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--model", choices=get_args(LLMModel), default="fanar-gemini")
    parser.add_argument("--workers", type=int, default=8, help="parallel LLM calls")
    parser.add_argument(
        "--limit", type=int, help="only generate this many (a random sample, for pilots)"
    )
    parser.add_argument(
        "--place-of-worship",
        action="store_true",
        help="keep seeds set at {place_of_worship} and allow the placeholder. Off by default: "
        "profiles have no religion/observances field to fill it from.",
    )
    args = parser.parse_args()

    seeds = load_jsonl(args.seeds, Seed)
    taxonomy = load_taxonomy(args.taxonomy)
    skill_names = {s.id: s.name for s in taxonomy.assessment_skills}
    targets = {t.id: t for t in taxonomy.story_targets}
    triggers = taxonomy.seed_vocab.triggers

    if not args.place_of_worship:
        before = len(seeds)
        seeds = [s for s in seeds if PLACE_OF_WORSHIP not in s.setting]
        print(f"skipping {before - len(seeds)} seed(s) set at {PLACE_OF_WORSHIP}")

    drop_partial_last_line(args.out)
    done = read_done(args.out)
    todo = [s for s in seeds if s.id not in done]
    if args.limit is not None:
        todo = random.Random(0).sample(todo, min(args.limit, len(todo)))

    # Plan and build every prompt up front so a seed/taxonomy mismatch fails before any API call.
    plans: dict[str, Plan] = {}
    for s in todo:
        target = targets.get(s.story_target_id)
        if target is None:
            raise SystemExit(f"seed {s.id}: unknown story target {s.story_target_id}")
        plans[s.id] = make_plan(s, target, triggers, args.place_of_worship)
    prompts = {sid: build_prompt(p, taxonomy, skill_names) for sid, p in plans.items()}
    print(f"{len(done)} done, {len(todo)} to go, {args.workers} workers -> {args.out}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with (
        args.out.open("a", encoding="utf-8") as out,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        futures = {
            pool.submit(generate, prompts[s.id], plans[s.id], args.model): s for s in todo
        }
        try:
            for i, future in enumerate(as_completed(futures), start=1):
                seed = futures[future]
                plan = plans[seed.id]
                response = future.result()
                if response is None:
                    failed += 1
                    print(f"[{i}/{len(todo)}] {seed.id}: failed, will retry on the next run")
                    continue

                scenario_text = response.scenario_prompt.strip()
                scenario = Scenario(
                    id=f"SC-{seed.id}",
                    seed_id=seed.id,
                    request=response.request.strip(),
                    scenario_prompt=scenario_text,
                    # Computed from the text rather than trusted from the model.
                    slots_used=sorted(set(SLOT_RE.findall(scenario_text))),
                    review_flags=clean_flags(response.review_flags),
                    request_style=plan.request_style.name,
                    opening=plan.opening,
                    trigger_hint=plan.trigger,
                )
                # Only the main thread writes, so lines never interleave.
                out.write(scenario.model_dump_json() + "\n")
                out.flush()
                print(f"[{i}/{len(todo)}] {seed.id}: ok ({plan.request_style.name})")
        except KeyboardInterrupt:
            print("Interrupted: cancelling queued calls (in-flight ones may take a moment)...")
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    print(f"finished: {len(todo) - failed} written, {failed} failed (re-run to retry them)")


if __name__ == "__main__":
    main()
