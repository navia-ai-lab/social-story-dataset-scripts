from typing import Literal

from pydantic import BaseModel, Field, model_validator

MIN_AGE = 3
MAX_AGE = 17


class SkillRefs(BaseModel):
    core: list[str] = []
    supporting: list[str] = []


class StoryTarget(BaseModel):
    id: str
    name: str
    group: str
    source: str
    assessment_skills: SkillRefs
    min_age: int = Field(ge=MIN_AGE, le=MAX_AGE)
    max_age: int = Field(ge=MIN_AGE, le=MAX_AGE)
    min_level: int | None = None
    notes: str | None = None
    situation_domain: str | None = None
    status: str | None = None

    @model_validator(mode="after")
    def check_age_range(self):
        if self.min_age > self.max_age:
            raise ValueError(
                f"{self.id}: min_age ({self.min_age}) > max_age ({self.max_age})"
            )
        return self

    def fits_age(self, age: int) -> bool:
        return self.min_age <= age <= self.max_age


class SituationDomain(BaseModel):
    id: str
    name: str
    story_targets: list[str]
    notes: str | None = None


class AssessmentSkill(BaseModel):
    id: str
    domain: str
    name: str
    level: int
    story_fit: Literal["core", "supporting", "none"]
    story_targets: list[str]
    reason: str | None = None


class SeedVocab(BaseModel):
    settings: list[str]
    partners: list[str]
    # Situational triggers, used as optional hints for the hard moment when generating scenarios.
    triggers: list[str] = []


class Meta(BaseModel):
    version: str
    source: str
    story_fit_values: dict[str, str]
    judge_criteria_from_assessment: list[str]


class Taxonomy(BaseModel):
    meta: Meta
    story_targets: list[StoryTarget]
    situation_domains: list[SituationDomain]
    assessment_skills: list[AssessmentSkill]
    seed_vocab: SeedVocab

class Seed(BaseModel):
    id: str
    story_target_id: str
    setting: str
    partner: str | None = None
    min_age: int = Field(ge=MIN_AGE, le=MAX_AGE)
    max_age: int = Field(ge=MIN_AGE, le=MAX_AGE)
    notes: str | None = None
    needs_review: bool = False
    review_reason: str | None = None

class Scenario(BaseModel):
    id: str
    seed_id: str
    request: str
    scenario_prompt: str
    slots_used: list[str]
    review_flags: list[str]
    # How the variety was steered (None for scenarios from the first run).
    request_style: str | None = None
    opening: str | None = None
    trigger_hint: str | None = None
