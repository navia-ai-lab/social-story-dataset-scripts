import argparse
import csv
import io
import json
import math
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from openai import APIConnectionError, InternalServerError, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from fabula_dataset.types import LearnerProfile, LearnerProfileConstraints
from fabula_dataset.wrapper import call_llm

MAX_PROFILES = 100
MAX_PER_REQUEST = 20
MAX_EXTRA_ATTEMPTS = 2
# APITimeoutError is a subclass of APIConnectionError, so it is covered too.
TRANSIENT_API_ERRORS = (APIConnectionError, RateLimitError, InternalServerError)
BACKOFF_BASE_SECONDS = 5
BACKOFF_MAX_SECONDS = 60


class LLMResponse(BaseModel):
    profiles: list[LearnerProfile] = Field(
        description="List of Learner Profiles based on given schema"
    )


def build_prompt(count: int, fixed: dict | None = None) -> str:
    # Prompt refined by Gemini
    prompt = f"""You are a specialized clinical data synthesizer expert in autism spectrum disorder (ASD) and special education. 
    Your task is to generate a batch of exactly {count} highly diverse, realistic, and clinically coherent learner profiles that conform strictly to the provided response schema.

    ### Diversity Requirements
    To ensure the synthetic dataset covers a wide spectrum, ensure balanced representation across:
    1. **Age & Demographics:** Diverse ages (toddlers to teens), genders, nationalities, and multilingual backgrounds.
    2. **Communication Spectrum:** Vary across all `verbalAbility` values (`non-verbal`, `minimal-verbal`, `emerging-verbal`, `verbal`, `fluent`) with appropriate `communicationModality` arrays (e.g., AAC, sign, gestures, speech).
    3. **Sensory Profiles:** Include varied sensory hyper- and hypo-sensitivities across auditory, visual, tactile, vestibular, proprioceptive, olfactory, and gustatory domains with realistic triggers (e.g., fluorescent lighting, loud sirens, specific textures).
    4. **Interests & Reinforcers:** Include both common age-appropriate interests and highly specialized hyper-fixations.
    5. **Family Members & Caretakers**: Include atleast 1 family member or caretaker for each entry with realistic attributes.

    ### Clinical Coherence Guidelines
    * Ensure logical consistency across fields (e.g., a `non-verbal` profile should not have an unrealistic functional word range or contradictory developmental markers).
    * Generate unique, realistic identifiers, names, and structured arrays for family members and caregivers.

    ### Validation Rules
    * Whenever a language, environment, `preferredLanguage`, or caregiver `role` field is or includes `other`, fill in the matching `...Other` field.
    * A language must not appear in both `primaryLanguage` and `secondaryLanguage`.
    * An environment must not appear in both `primaryEnvironment` and `secondaryEnvironment`.
    * Omit `picture` for family members and caregivers.
    """

    if not fixed:
        return prompt

    return f"""{prompt}
    ### Fixed Values (these take precedence over the Diversity Requirements)
    Every profile in the batch MUST use exactly these values, copied verbatim:
    {json.dumps(fixed, ensure_ascii=False)}
    * For `communicationModality`, use exactly the listed values, with no additions or omissions.
    * For `sensoryProfile`, only the listed domains are fixed.
    * All other fields must still be highly diverse across profiles and clinically consistent with the fixed values.
    """


def mismatched_fields(profile: LearnerProfile, fixed: dict) -> list[str]:
    """Names of the fixed fields that the profile does not respect."""
    data = profile.model_dump(mode="json", exclude_none=True)
    mismatches = []

    for field, expected in fixed.items():
        actual = data.get(field)
        if field == "sensoryProfile":
            matches = all(actual.get(k) == v for k, v in expected.items())
        elif field == "communicationModality":
            matches = {v.strip().casefold() for v in actual} == {
                v.strip().casefold() for v in expected
            }
        elif field == "nationality":
            matches = (actual or "").strip().casefold() == expected.strip().casefold()
        else:
            matches = actual == expected
        if not matches:
            mismatches.append(field)

    return mismatches


def log_to_stderr(message: str) -> None:
    print(message, file=sys.stderr)


class PartialGenerationError(RuntimeError):
    """Raised when fewer profiles than requested were generated.

    `profiles` holds the ones that were accepted, so callers can keep them.
    """

    def __init__(self, message: str, profiles: list[LearnerProfile]):
        super().__init__(message)
        self.profiles = profiles


def generate_profiles(
    total: int,
    constraints: LearnerProfileConstraints | None = None,
    log: Callable[[str], None] = log_to_stderr,
    on_rejected: Callable[[LearnerProfile], None] | None = None,
    max_attempts: int | None = None,
) -> list[LearnerProfile]:
    fixed = constraints.fixed_values() if constraints else {}
    collected: list[LearnerProfile] = []
    if max_attempts is None:
        max_attempts = math.ceil(total / MAX_PER_REQUEST) + MAX_EXTRA_ATTEMPTS
    api_failures = 0

    for attempt in range(1, max_attempts + 1):
        if len(collected) >= total:
            break
        batch_size = min(total - len(collected), MAX_PER_REQUEST)

        try:
            response = call_llm(
                model="fanar-gemini",
                response_schema=LLMResponse,
                prompt=build_prompt(batch_size, fixed),
            )
        except ValidationError as e:
            log(f"Attempt {attempt}: invalid response. {e}")
            continue
        except TRANSIENT_API_ERRORS as e:
            api_failures += 1
            wait = min(BACKOFF_BASE_SECONDS * 2 ** (api_failures - 1), BACKOFF_MAX_SECONDS)
            log(f"Attempt {attempt}: API error ({type(e).__name__}: {e}).")
            if attempt < max_attempts:
                log(f"Retrying in {wait}s...")
                time.sleep(wait)
            continue

        profiles = response.profiles if isinstance(response, LLMResponse) else []
        accepted = []
        rejected_fields: set[str] = set()
        for profile in profiles:
            mismatches = mismatched_fields(profile, fixed)
            if mismatches:
                rejected_fields.update(mismatches)
                if on_rejected:
                    on_rejected(profile)
            else:
                accepted.append(profile)
        collected.extend(accepted[:batch_size])

        rejected = len(profiles) - len(accepted)
        if rejected:
            log(
                f"Attempt {attempt}: rejected {rejected} of {len(profiles)} profiles "
                f"not matching fixed values ({', '.join(sorted(rejected_fields))})."
            )
        if len(accepted) < batch_size:
            log(
                f"Attempt {attempt}: requested {batch_size} profiles, accepted {len(accepted)}. "
                f"Have {len(collected)}/{total}."
            )

    if len(collected) != total:
        raise PartialGenerationError(
            f"Expected {total} profiles but only generated {len(collected)} after {max_attempts} attempts.",
            collected,
        )
    return collected


def to_cell(value: object) -> object:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def profiles_to_csv(profiles: list[LearnerProfile]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(LearnerProfile.model_fields))
    writer.writeheader()
    for profile in profiles:
        row = profile.model_dump(mode="json", exclude_none=True)
        writer.writerow({key: to_cell(value) for key, value in row.items()})
    return buffer.getvalue()


def save_profiles_to_csv(profiles: list[LearnerProfile], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profiles_to_csv(profiles), encoding="utf-8", newline="")


def profile_count(value: str) -> int:
    if not value.isdecimal() or not 1 <= int(value) <= MAX_PROFILES:
        raise argparse.ArgumentTypeError(
            f'invalid count "{value}": must be an integer between 1 and {MAX_PROFILES}'
        )
    return int(value)


def default_output_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%fZ")
    return Path("output") / f"learners-{timestamp}.csv"


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic learner profiles via LLM."
    )
    parser.add_argument(
        "number_of_profiles",
        type=profile_count,
        help=f"Number of profiles to generate (1-{MAX_PROFILES})",
    )
    parser.add_argument(
        "filename",
        type=Path,
        nargs="?",
        help="Output CSV filename (default: output/learners-<timestamp>.csv)",
    )
    args = parser.parse_args()
    path = args.filename or default_output_path()

    print(f"Generating {args.number_of_profiles} profiles...")
    try:
        profiles = generate_profiles(args.number_of_profiles)
    except RuntimeError as e:
        sys.exit(str(e))

    save_profiles_to_csv(profiles, path)
    print(f"CSV saved to {path}")


if __name__ == "__main__":
    main()
