"""Generate a personalised social story for every (learner profile, scenario) pair.

For n learners and m scenarios this writes n * m stories: each learner gets one story per scenario.
Whether a pair actually suits the learner is left to a later judge pass.

The prompt is adapted from the therapy platform's socialStory.ts (Carol Gray 10.4 criteria,
readability targets calibrated to age and functional word range), extended with the full learner
profile. The story writer fills the scenario's placeholders ({partner_name}, {snack}, ...) from the
profile. Every response is checked and failures are retried with the problems fed back:
  readability:   page count, sentences per page, words per sentence
  banned words:  second person, authoritarian words, "I will try to", diagnostic labels
  placeholders:  no {...} or [...] left, and the child's first name is used
  coaching:      at most one coaching sentence (declared by the model, plus "I can ..." style
                 sentences detected in code) and descriptive >= 4 x coaching

Stories are appended as they finish; re-running skips pairs that already have a story, so an
interrupted or partly failed run can simply be re-run. Learners are identified by their
learner_id (story ids look like STORY-L<learner_id>-<scenario_id>); files without ids can be
fixed with the add_learner_ids script.

Example:
  python -m fabula_dataset.scripts.social_stories.create_stories.generate_social_stories \\
      output/controlled-learners.jsonl --limit 40
"""

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from itertools import islice, product
from pathlib import Path
from typing import get_args

from pydantic import BaseModel, Field, ValidationError

from fabula_dataset.scripts.learner_profile.generate_profiles import (
    BACKOFF_BASE_SECONDS,
    BACKOFF_MAX_SECONDS,
    TRANSIENT_API_ERRORS,
)
from fabula_dataset.scripts.social_stories.create_scenarios.generate_scenarios import (
    BASE_SLOTS,
    EMERGENCY_NUMBER,
    PARTNER_NAME,
    PLACE_OF_WORSHIP,
    PLACE_OF_WORSHIP_DESC,
    SLOT_RE,
    drop_partial_last_line,
)
from fabula_dataset.scripts.social_stories.create_scenarios.seed_checks import LLMModel
from fabula_dataset.scripts.social_stories.create_scenarios.types import Scenario
from fabula_dataset.types import LearnerProfile, LearnerRecord
from fabula_dataset.utils import load_jsonl
from fabula_dataset.wrapper import call_llm

SCENARIOS_PATH = Path("output/scenarios.jsonl")
OUT_PATH = Path("output/stories.jsonl")
ATTEMPTS = 4
DEFAULT_WORKERS = 16
MIN_PAGES = 5
MAX_PAGES = 12

# ----------------------------------------------------------------------------- ids


def load_learners(path: Path) -> list[LearnerRecord]:
    """Learner profiles with their learner_id (exits if any are missing or duplicated)."""
    try:
        learners = load_jsonl(path, LearnerRecord)
    except ValidationError as e:
        if any(err["loc"] == ("learner_id",) for err in e.errors()):
            sys.exit(
                f"{path} has profiles without a learner_id. Add them first with:\n"
                f"  uv run poe add-learner-ids {path}"
            )
        raise
    duplicates = [i for i, n in Counter(r.learner_id for r in learners).items() if n > 1]
    if duplicates:
        sys.exit(f"{path} has duplicate learner_ids: {sorted(duplicates)[:10]}")
    return learners


STORY_TARGET_RE = re.compile(r"^(ST-[A-Z]+-\d+)")


def story_target_id(scenario: Scenario) -> str | None:
    match = STORY_TARGET_RE.match(scenario.seed_id)
    return match.group(1) if match else None


def first_name(profile: LearnerProfile) -> str:
    return profile.name.split()[0]


# ----------------------------------------------------------------------------- readability


@dataclass(frozen=True)
class Readability:
    max_words: int
    max_passives: str
    max_negation: str
    pronoun_guidance: str
    min_sentences_per_page: int
    max_sentences_per_page: int
    min_pages: int = MIN_PAGES
    max_pages: int = MAX_PAGES


def readability_targets(age: int | None, functional_word_range: str | None) -> Readability:
    """Same tiers as getReadabilityTargets in socialStory.ts."""
    a = min(18, max(3, age if age is not None else 10))  # no learner -> middle tier
    if a <= 5:
        words, passives, negation, pronouns = (
            6,
            "0 (strict active voice only)",
            "1.0% (max 1 negation)",
            "Use names/nouns instead of pronouns",
        )
    elif a <= 9:
        words, passives, negation, pronouns = (
            12,
            "0 (strict active voice only)",
            "1.5%",
            "Keep pronouns low; prefer concrete nouns",
        )
    elif a <= 14:
        words, passives, negation, pronouns = (
            15,
            "Maximum 1 in the whole text",
            "2.0%",
            "Balanced; keep pronoun references clear",
        )
    else:
        words, passives, negation, pronouns = (
            18,
            "Maximum 2 in the whole text",
            "2.5%",
            "Standard clear prose",
        )

    if functional_word_range in ("0", "1-25"):
        ability_words, min_s, max_s = 4, 1, 2
    elif functional_word_range == "26-100":
        ability_words, min_s, max_s = 6, 1, 3
    elif functional_word_range == "101-200":
        ability_words, min_s, max_s = 9, 2, 4
    else:
        ability_words, min_s, max_s = words, 2, 5

    return Readability(
        max_words=min(words, ability_words),
        max_passives=passives,
        max_negation=negation,
        pronoun_guidance=pronouns,
        min_sentences_per_page=min_s,
        max_sentences_per_page=max_s,
    )


# ----------------------------------------------------------------------------- prompt

SLOT_DESCRIPTIONS = {
    **BASE_SLOTS,
    PLACE_OF_WORSHIP: PLACE_OF_WORSHIP_DESC,
    PARTNER_NAME: (
        "the name of the family member or caregiver from the profile whose relation or role "
        "matches the person described in the scenario (use their preferredName if given). If "
        'nobody in the profile matches, refer to the person by their role (e.g. "my aunt")'
    ),
    EMERGENCY_NUMBER: (
        'write "the emergency number" (do not write digits: the learner\'s country of residence '
        "is not known)"
    ),
}

# Family member / caregiver fields that are irrelevant to the story text (hasASD would also
# invite diagnostic language, which stories must not contain).
OMITTED_MEMBER_FIELDS = {"id", "picture", "hasASD"}

STORY_PROMPT = """\
You are an expert clinical psychologist specializing in writing Social Stories for autistic \
individuals, strictly adhering to Carol Gray's 10.4 criteria.
Your goal is to share accurate, meaningful social information in a patient, safe, and supportive \
quality rather than demanding, commanding, or forcing behavioral compliance.

Write a Social Story for the learner below, about the following situation.

### SITUATION
{scenario}

### LEARNER PROFILE
{profile}

### PERSONALIZATION RULES
- **Name:** The story is about {first_name}. Use the name {first_name} at least once (for example \
"My name is {first_name}." on the first page). Never call them "the child".
- **Placeholders:** The situation contains placeholders in braces. Replace every one with a \
concrete detail that fits this learner; never leave braces in the story:
{slots}
- **Culture:** Choose foods, greetings, celebrations, transport and other everyday details that \
fit the learner's nationality ({nationality}), languages and family, without stereotypes.
- **Communication:** The situation may list several ways to communicate. Show only the ways this \
learner actually uses (communicationModality, verbalAbility). Do not show a non-verbal or \
minimally verbal learner speaking in full sentences.
- **Conditional Trigger Relevance:** Evaluate the learner's sensory triggers against the \
situation. Only mention a trigger if it is highly probable or directly present in that \
environment. For example: if the trigger is olfactory (e.g., cooking odors) but the situation is \
"Reading a book at the school library," DO NOT mention smells. Never manufacture artificial \
distress or introduce irrelevant triggers where they do not naturally occur. The same applies to \
sensory preferences and sensoryNotes: use them only where they help in this situation.
- **Interests and strengths:** Where it fits naturally, connect the story to the learner's \
interests, reinforcers or preferred activities (Criterion 4 and 7). Do not force them in.
- **People:** Use names from familyMembers and caregivers when the situation involves those \
people. Do not invent extra named relatives.

### CRITICAL LINGUISTIC AND READABILITY TARGETS (CALIBRATED FOR AGE {age})
- **Max Sentence Length:** Under no circumstance should any sentence exceed {max_words} words.
- **Passive Voice Constraint:** Allowed passive voice structures = {max_passives}. Rephrase \
passives to active voice.
- **Negation Density:** Keep logical negations under {max_negation}. Frame instructions positively.
- **Referential Clarity & Pronoun Density:** {pronoun_guidance}. Prevent tracking ambiguity.

### THE CAROL GRAY 10.4 FRAMEWORK CRITERIA
1. **One Philosophy, Definition, and Goal (Criterion 1):** Grounded entirely in *Social \
Humility*. Acknowledge that your mind is fallible and cast assumptions aside. The goal is ensuring \
the intended message remains intact, patient, and supportive from Author to Audience. It must \
never force compliance or support a faulty rationale.
2. **Discovery (Criterion 2):** Use the learner profile and the situation to understand the \
Audience in relation to the context and identify the precise focus of the story.
3. **Structure (Criterion 3):** The story must have exactly one title (meaningfully representing \
the topic), three parts (an Introduction that sets the scene, a Body that adds chronological \
detail, and a Conclusion that reinforces/summarizes), and a MAXIMUM of two sentence types: \
Descriptive and Coaching.
4. **Format (Criterion 4):** Tailor the text length and delivery to the specific abilities, \
attention span, learning styles, and whenever possible, the talents and interests of the Audience.
5. **Tone (Criterion 5):** Keep a safe, patient, positive, and accurate "voice." Never use Second \
Person ("you", "your") as it feels demanding. Avoid authoritarian terms like "must", "should", \
"have to", "always", or "never".
6. **Questions (Criterion 6):** Clearly answer relevant 'WH' questions describing the context: \
Where (place), When (time), Who (people), What (cues), How (activities/statements), and Why (the \
underlying social rationale).
7. **Celebrate (Criterion 7):** Affirm what the Audience does well or frame the context with \
positive reinforcement.
8. **Formula (Criterion 8):** Descriptive sentences must appear at least four times as often as \
Coaching sentences. You are limited to a MAXIMUM of one single sentence that Coaches the Audience \
per story. The story title counts as a Descriptive sentence.
9. **Revise (Criterion 9):** Check and correct the text until it satisfies all criteria.

### SENTENCE TYPE DEFINITIONS
You are strictly limited to using ONLY these two sentence categories:
- **Descriptive Sentences:** Objectively describe factual aspects of the context (both external \
factors like settings and internal factors like feelings/perceptions). Free of bias, judgment, or \
devaluation. (e.g., "Children learn math at school. Reviewing old problems helps my brain stay \
strong.")
- **Coaching Sentences:** Gently guide via descriptions of effective responses, e.g. "I can ask \
to take a walk if I need a break." Any sentence saying what {first_name} can or could do counts \
as coaching. Only ONE is allowed in the whole story: describe other helpful actions as facts \
instead (e.g. "Many children ask for a break." rather than "I can ask for a break.").

### STORY STRUCTURE
- Between {min_pages} and {max_pages} pages.
- Each page has between {min_sentences} and {max_sentences} sentences. This limit is calibrated \
to the learner's ability, so spread the story across more pages rather than adding sentences to a \
page.
- Page 1: Introduction (sets the scene, states the situation factually).
- Middle pages: Body (walks through the sequence of events step by step, in chronological order).
- Last page: Conclusion (affirms the experience, reinforces calm closure, no new information).

### PERSPECTIVE AND TONE
- Write entirely in first person ("I", "me", "my").
- NEVER use "you", "your", "must", "should", "have to", "always", or "never".
- NEVER use "I will try to" to soften instructions; use definitive but gentle statements.

### WHAT TO AVOID
- **NO LITERAL INACCURACY:** Words must mean exactly what they say. Absolutely NO idioms, \
metaphors, figures of speech, or sarcasm (e.g., do NOT use phrases like "take a seat", "hold your \
horses", "it's raining cats and dogs", or "in a split second").
- DO NOT assume or dictate the learner's internal emotional state (e.g., do not write "I will \
think this is fun").
- DO NOT list rules, commands, or demands disguised as sentences.
- DO NOT reference autism, diagnoses, or clinical labels in the story text.

### EXAMPLES OF VALID 10.4 SOCIAL STORIES (format only; your story must follow the limits above)
1. When I go to the movies:
    When I go to the movies, I wait in line to get my ticket. Sometimes we buy snacks.
    In the theater, we pick a seat and sit down.
    The theater might be dark. The theater might be loud. I can ask to take a walk.
    When I am in the theater, I look at the big screen. I keep my voice quiet.
    I am sitting safely with my family, and this is okay.
2. Math at school:
    Children learn math at school. Sometimes math worksheets have problems I already know how to do.
    Reviewing old problems helps my brain stay strong.
    My teacher gives the same math work to everyone in the class. That is the teacher's job.
    My job is to finish my worksheet. When I complete my work, my teacher gives me new puzzles.
    Solving new math puzzles feels satisfying.

### OUTPUT
- title: the story title.
- pages: one string per page, holding only that page's sentences.
- coaching_sentence: the single coaching sentence copied exactly from the pages, or null if there \
is none.
"""


def profile_for_prompt(profile: LearnerProfile) -> str:
    data = profile.model_dump(mode="json", exclude_none=True)
    for key in ("familyMembers", "caregivers"):
        data[key] = [
            {k: v for k, v in member.items() if k not in OMITTED_MEMBER_FIELDS}
            for member in data.get(key, [])
        ]
    data = {k: v for k, v in data.items() if v not in ([], {}, "")}
    return json.dumps(data, ensure_ascii=False, indent=2)


def build_prompt(profile: LearnerProfile, scenario: Scenario, targets: Readability) -> str:
    slots = sorted(set(SLOT_RE.findall(scenario.scenario_prompt)))
    slot_lines = (
        "\n".join(f"  - {s}: {SLOT_DESCRIPTIONS.get(s, 'fill from the profile')}" for s in slots)
        or "  - (none in this situation)"
    )
    # str.format does not re-parse inserted values, so braces inside them are safe.
    return STORY_PROMPT.format(
        scenario=scenario.scenario_prompt,
        profile=profile_for_prompt(profile),
        first_name=first_name(profile),
        slots=slot_lines,
        nationality=profile.nationality or "not given",
        age=profile.age,
        max_words=targets.max_words,
        max_passives=targets.max_passives,
        max_negation=targets.max_negation,
        pronoun_guidance=targets.pronoun_guidance,
        min_pages=targets.min_pages,
        max_pages=targets.max_pages,
        min_sentences=targets.min_sentences_per_page,
        max_sentences=targets.max_sentences_per_page,
    )


# ----------------------------------------------------------------------------- checks


class StoryResponse(BaseModel):
    title: str
    pages: list[str]
    coaching_sentence: str | None = Field(
        default=None,
        description="The single coaching sentence, copied exactly from the pages, or null",
    )


ABBREVIATION_RE = re.compile(r"\b(Mr|Mrs|Ms|Dr|St)\.")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"”’)])\s+")
WORD_RE = re.compile(r"[\w'’-]+")

BANNED_PATTERNS = [
    (re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.I), "second person"),
    (re.compile(r"\b(?:must|should|always|never)\b", re.I), "authoritarian word"),
    (re.compile(r"\b(?:have|has|had) to\b", re.I), "authoritarian word"),
    (re.compile(r"\bwill try to\b", re.I), '"will try to"'),
    (
        re.compile(
            r"\b(?:autism|autistic|asd|diagnos\w*|disorder|disabilit\w*|special needs)\b", re.I
        ),
        "clinical label",
    ),
]
LEFTOVER_PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}|\[[^\[\]]*\]|[{}]")
# Perception verbs: "I can see the screen" describes, it does not coach.
PERCEPTION = r"see|hear|feel|smell|taste|notice|watch|look"


def split_sentences(text: str) -> list[str]:
    protected = ABBREVIATION_RE.sub(r"\1<dot>", text.strip())
    return [
        s.replace("<dot>", ".").strip()
        for s in SENTENCE_END_RE.split(protected)
        if s.strip()
    ]


def word_count(sentence: str) -> int:
    return len(WORD_RE.findall(sentence))


def normalise(sentence: str) -> str:
    return " ".join(WORD_RE.findall(sentence.casefold()))


def coaching_re(name: str) -> re.Pattern[str]:
    """Sentences saying what the learner (or "we") can/could do, i.e. likely coaching."""
    return re.compile(
        rf"\b(?:I|we|{re.escape(name)})\s+(?:can|could)\s+(?!(?:{PERCEPTION})\b)\w+", re.I
    )


def problems(response: StoryResponse, profile: LearnerProfile, targets: Readability) -> list[str]:
    """Rule violations in a story. An empty list means it is accepted."""
    found: list[str] = []
    title = response.title.strip()
    pages = [p.strip() for p in response.pages if p.strip()]
    if not title or not pages:
        return ["title and pages must both be non-empty."]

    # Readability
    if not targets.min_pages <= len(pages) <= targets.max_pages:
        found.append(
            f"The story has {len(pages)} pages; it must have {targets.min_pages}-"
            f"{targets.max_pages}."
        )
    sentences: list[str] = []
    for number, page in enumerate(pages, start=1):
        page_sentences = split_sentences(page)
        sentences.extend(page_sentences)
        n = len(page_sentences)
        if not targets.min_sentences_per_page <= n <= targets.max_sentences_per_page:
            found.append(
                f"Page {number} has {n} sentences; each page needs "
                f"{targets.min_sentences_per_page}-{targets.max_sentences_per_page}."
            )
    too_long = [s for s in sentences if word_count(s) > targets.max_words]
    if too_long:
        found.append(
            f"These sentences exceed {targets.max_words} words: "
            + " | ".join(f'"{s}" ({word_count(s)})' for s in too_long[:5])
        )

    # Banned words
    text = "\n".join([title, *pages])
    for pattern, reason in BANNED_PATTERNS:
        hits = sorted({m.group(0).lower() for m in pattern.finditer(text)})
        if hits:
            found.append(f"Remove {reason} ({', '.join(hits)}).")

    # Placeholders and name
    if leftovers := sorted(set(LEFTOVER_PLACEHOLDER_RE.findall(text))):
        found.append(
            "Placeholders or brackets are left in the story: "
            + ", ".join(leftovers)
            + ". Replace them with concrete details from the profile."
        )
    name = first_name(profile)
    if not re.search(rf"\b{re.escape(name)}\b", text, re.I):
        found.append(f'The learner\'s name "{name}" is never used.')

    # Coaching sentences
    normalised = {normalise(s): s for s in sentences}
    coaching: dict[str, str] = {}
    declared = (response.coaching_sentence or "").strip()
    if declared:
        key = normalise(declared)
        if key in normalised:
            coaching[key] = normalised[key]
        else:
            found.append(
                "coaching_sentence must be copied exactly from one of the pages (or be null)."
            )
    pattern = coaching_re(name)
    for s in sentences:
        if pattern.search(s):
            coaching.setdefault(normalise(s), s)
    if len(coaching) > 1:
        found.append(
            f"The story has {len(coaching)} coaching sentences; at most 1 is allowed: "
            + " | ".join(f'"{s}"' for s in coaching.values())
            + '. Keep one and rewrite the others as descriptive facts (no "I can ..." / '
            '"we can ...").'
        )
    descriptive = len(sentences) + 1 - len(coaching)  # the title counts as descriptive
    if descriptive < 4 * len(coaching):
        found.append(
            f"Descriptive sentences ({descriptive}) must be at least 4x the coaching sentences "
            f"({len(coaching)})."
        )
    return found


# ----------------------------------------------------------------------------- generation


class Story(BaseModel):
    id: str
    learner_id: int
    # Stored so a resumed run can tell if it was given a different learners file whose ids
    # overlap with the one these stories were generated from.
    learner_name: str
    scenario_id: str
    seed_id: str
    story_target_id: str | None
    request: str
    title: str
    pages: list[str]
    coaching_sentence: str | None
    readability: dict
    scenario_review_flags: list[str]
    model: str
    attempts: int


@dataclass(frozen=True)
class Job:
    profile: LearnerRecord
    scenario: Scenario

    @property
    def learner_id(self) -> int:
        return self.profile.learner_id

    @property
    def story_id(self) -> str:
        return f"STORY-L{self.learner_id}-{self.scenario.id}"


STORY_ID_RE = re.compile(r"^STORY-L(?P<learner>\d+)-(?P<scenario>.+)$")


def generate(job: Job, model: LLMModel) -> Story | None:
    word_range = job.profile.functionalWordRange
    targets = readability_targets(job.profile.age, word_range.value if word_range else None)
    prompt = build_prompt(job.profile, job.scenario, targets)
    feedback = ""
    api_failures = 0
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = call_llm(prompt + feedback, model, StoryResponse)
        except TRANSIENT_API_ERRORS as e:
            api_failures += 1
            wait_s = min(BACKOFF_BASE_SECONDS * 2 ** (api_failures - 1), BACKOFF_MAX_SECONDS)
            print(
                f"  {job.story_id} attempt {attempt}/{ATTEMPTS}: {type(e).__name__}, "
                f"retrying in {wait_s}s",
                file=sys.stderr,
            )
            time.sleep(wait_s)
            continue
        except Exception as e:  # bad JSON, validation errors, ...
            print(
                f"  {job.story_id} attempt {attempt}/{ATTEMPTS}: {type(e).__name__}: {e}",
                file=sys.stderr,
            )
            continue
        if not isinstance(response, StoryResponse):
            continue
        issues = problems(response, job.profile, targets)
        if not issues:
            return Story(
                id=job.story_id,
                learner_id=job.learner_id,
                learner_name=job.profile.name,
                scenario_id=job.scenario.id,
                seed_id=job.scenario.seed_id,
                story_target_id=story_target_id(job.scenario),
                request=job.scenario.request,
                title=response.title.strip(),
                pages=[p.strip() for p in response.pages if p.strip()],
                coaching_sentence=(response.coaching_sentence or "").strip() or None,
                readability=asdict(targets),
                scenario_review_flags=job.scenario.review_flags,
                model=model,
                attempts=attempt,
            )
        print(
            f"  {job.story_id} attempt {attempt}/{ATTEMPTS} rejected: {'; '.join(issues)}",
            file=sys.stderr,
        )
        feedback = (
            "\n### YOUR PREVIOUS ANSWER WAS REJECTED\n"
            + "\n".join(f"- {i}" for i in issues)
            + "\nWrite a new story that fixes these problems and follows every rule above.\n"
        )
    return None


# ----------------------------------------------------------------------------- io


def read_done(path: Path) -> dict[str, tuple[int, str | None]]:
    """Story id -> (learner_id, learner_name) for every story already written."""
    done: dict[str, tuple[int, str | None]] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done[row["id"]] = (row["learner_id"], row.get("learner_name"))
                except (json.JSONDecodeError, KeyError):
                    pass
    return done


def check_same_learners(
    done: dict[str, tuple[int, str | None]],
    learners: list[LearnerRecord],
    learners_path: Path,
    out_path: Path,
) -> None:
    """Exit if existing stories use learner_ids that belong to a different learner here.

    Catches resuming an output with a different learners file whose ids overlap (e.g. two
    separate generation runs, both numbered from 1). Ids missing from this file are fine: the
    file may be a subset.
    """
    names = {r.learner_id: r.name for r in learners}
    mismatched = sorted(
        {
            (lid, name, names[lid])
            for lid, name in done.values()
            if name is not None and lid in names and names[lid] != name
        }
    )
    if mismatched:
        examples = "; ".join(
            f"learner_id {lid}: story has {name!r}, file has {now!r}"
            for lid, name, now in mismatched[:5]
        )
        sys.exit(
            f"{learners_path} is not the learners file {out_path} was generated from "
            f"({len(mismatched)} learner_ids belong to different learners, e.g. {examples}). "
            "Use the original learners file or a different --out."
        )


def run(jobs: Iterable[Job], total: int, model: LLMModel, workers: int, out_path: Path) -> int:
    """Generate all jobs with `workers` parallel calls; returns the number that failed.

    Jobs are pulled lazily through a bounded window, so n * m pairs never sit in memory.
    Only this (main) thread writes the output file.
    """
    failed = 0
    queue: Iterator[Job] = iter(jobs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        out_path.open("a", encoding="utf-8") as out,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        pending: dict[Future, Job] = {
            pool.submit(generate, job, model): job for job in islice(queue, workers * 2)
        }
        done_count = 0
        try:
            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    job = pending.pop(future)
                    done_count += 1
                    story = future.result()
                    if story is None:
                        failed += 1
                        print(
                            f"[{done_count}/{total}] {job.story_id}: failed, will retry on the "
                            "next run"
                        )
                    else:
                        out.write(story.model_dump_json() + "\n")
                        out.flush()
                        print(
                            f"[{done_count}/{total}] {job.story_id}: ok "
                            f"({len(story.pages)} pages, attempt {story.attempts})"
                        )
                    for next_job in islice(queue, 1):
                        pending[pool.submit(generate, next_job, model)] = next_job
        except KeyboardInterrupt:
            print("Interrupted: cancelling queued calls (in-flight ones may take a moment)...")
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return failed


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("learners", type=Path, help="Learner profiles JSONL")
    parser.add_argument("--scenarios", type=Path, default=SCENARIOS_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--model", choices=get_args(LLMModel), default="fanar-gemini")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="parallel LLM calls"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="only generate this many pairs (a random sample, for pilots)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    learners = load_learners(args.learners)
    scenarios = load_jsonl(args.scenarios, Scenario)

    drop_partial_last_line(args.out)
    done = read_done(args.out)
    check_same_learners(done, learners, args.learners, args.out)
    # Count only this run's pairs (e.g. --scenarios may be a subset of what was run before).
    learner_ids = {r.learner_id for r in learners}
    scenario_ids = {s.id for s in scenarios}
    done_here = sum(
        1
        for story_id in done
        if (m := STORY_ID_RE.match(story_id))
        and int(m["learner"]) in learner_ids
        and m["scenario"] in scenario_ids
    )
    total = len(learners) * len(scenarios)
    to_go = total - done_here

    def pending_jobs() -> Iterator[Job]:
        # Learner-major order: each learner's m stories are generated together.
        for profile, scenario in product(learners, scenarios):
            job = Job(profile, scenario)
            if job.story_id not in done:
                yield job

    jobs: Iterable[Job] = pending_jobs()
    if args.limit is not None:
        jobs = random.Random(0).sample(list(jobs), min(args.limit, to_go))
        to_go = len(jobs)

    print(
        f"{len(learners)} learners x {len(scenarios)} scenarios = {total} stories: "
        f"{done_here} done, {to_go} to go, {args.workers} workers -> {args.out}"
    )
    failed = run(jobs, to_go, args.model, args.workers, args.out)
    print(f"finished: {to_go - failed} written, {failed} failed (re-run to retry them)")


if __name__ == "__main__":
    main()
