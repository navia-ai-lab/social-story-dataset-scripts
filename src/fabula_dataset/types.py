from enum import Enum
from typing import Annotated, List, Literal, Optional, Union
from pydantic import (
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


class GenderEnum(str, Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"
    PREFER_NOT_TO_SAY = "prefer-not-to-say"


class VerbalAbilityEnum(str, Enum):
    NON_VERBAL = "non-verbal"
    MINIMAL_VERBAL = "minimal-verbal"
    EMERGING_VERBAL = "emerging-verbal"
    VERBAL = "verbal"
    FLUENT = "fluent"


class FunctionalWordRangeEnum(str, Enum):
    ZERO = "0"
    ONE_TO_TWENTY_FIVE = "1-25"
    TWENTY_SIX_TO_HUNDRED = "26-100"
    HUNDRED_ONE_TO_TWO_HUNDRED = "101-200"
    TWO_HUNDRED_ONE_PLUS = "201+"


LanguageType = Literal["en", "ar", "other"]
EnvironmentType = Literal[
    "mainstream-school", "special-needs-school", "clinic", "home", "other"
]
RelationType = Literal[
    "parent", "sibling", "grandparent", "aunt-uncle", "cousin", "other"
]
CaregiverRoleType = Literal[
    "nanny", "support-worker", "shadow-teacher", "live-in-carer", "other"
]
SensitivityType = Literal[
    "over-sensitive", "typical", "under-sensitive", "not-assessed"
]

Name = Annotated[str, StringConstraints(min_length=1, max_length=100)]
ShortText = Annotated[str, StringConstraints(max_length=100)]
OtherText = Annotated[str, StringConstraints(max_length=200)]
PictureUrl = Union[AnyUrl, Literal[""]]


def _require_other(selected: bool, detail: Optional[str], field: str) -> None:
    if selected and not (detail or "").strip():
        raise ValueError(f"{field} must be specified when 'other' is selected")


class FamilyMember(BaseModel):
    id: str
    name: Name
    preferredName: Optional[ShortText] = None
    picture: Optional[PictureUrl] = None
    relation: RelationType
    hasASD: bool = False
    preferredLanguage: Optional[LanguageType] = None
    preferredLanguageOther: Optional[OtherText] = None

    @model_validator(mode="after")
    def check_other_fields(self):
        _require_other(
            self.preferredLanguage == "other",
            self.preferredLanguageOther,
            "preferredLanguageOther",
        )
        return self


class Caregiver(BaseModel):
    id: str
    name: Name
    preferredName: Optional[ShortText] = None
    picture: Optional[PictureUrl] = None
    role: CaregiverRoleType
    roleOther: Optional[ShortText] = None
    preferredLanguage: Optional[LanguageType] = None
    preferredLanguageOther: Optional[OtherText] = None
    hoursPerWeek: Optional[Union[int, float]] = Field(default=None, ge=0, le=168)

    @model_validator(mode="after")
    def check_other_fields(self):
        _require_other(self.role == "other", self.roleOther, "roleOther")
        _require_other(
            self.preferredLanguage == "other",
            self.preferredLanguageOther,
            "preferredLanguageOther",
        )
        return self


class SensoryProfile(BaseModel):
    auditory: Optional[SensitivityType] = None
    visual: Optional[SensitivityType] = None
    tactile: Optional[SensitivityType] = None
    vestibular: Optional[SensitivityType] = None
    proprioceptive: Optional[SensitivityType] = None
    olfactory: Optional[SensitivityType] = None
    gustatory: Optional[SensitivityType] = None


class SensoryDetails(BaseModel):
    auditory: Optional[List[ShortText]] = None
    visual: Optional[List[ShortText]] = None
    tactile: Optional[List[ShortText]] = None
    vestibular: Optional[List[ShortText]] = None
    proprioceptive: Optional[List[ShortText]] = None
    olfactory: Optional[List[ShortText]] = None
    gustatory: Optional[List[ShortText]] = None


class LearnerProfileConstraints(BaseModel):
    """Partial learner profile: any field that is set is fixed during generation."""

    model_config = ConfigDict(extra="forbid")

    age: Optional[int] = Field(default=None, ge=0, le=120)
    gender: Optional[GenderEnum] = None
    nationality: Optional[ShortText] = None
    verbalAbility: Optional[VerbalAbilityEnum] = None
    functionalWordRange: Optional[FunctionalWordRangeEnum] = None
    communicationModality: Optional[List[str]] = None
    sensoryProfile: Optional[SensoryProfile] = None

    def fixed_values(self) -> dict:
        """Only the constrained fields, in JSON form. Empty values are unconstrained."""
        values = self.model_dump(mode="json", exclude_none=True)
        return {k: v for k, v in values.items() if v not in ("", [], {})}


class LearnerProfile(BaseModel):
    name: Name
    age: int = Field(ge=0, le=120)
    gender: GenderEnum
    nationality: Optional[ShortText] = None
    primaryLanguage: List[LanguageType] = Field(min_length=1)
    primaryLanguageOther: Optional[OtherText] = Field(
        default=None,
        description="If primaryLanguage includes 'other', state the actual language here",
    )
    secondaryLanguage: List[LanguageType] = Field(default_factory=list)
    secondaryLanguageOther: Optional[OtherText] = Field(
        default=None,
        description="If secondaryLanguage includes 'other', state the actual language here",
    )
    familyMembers: List[FamilyMember] = Field(default_factory=list)
    caregivers: List[Caregiver] = Field(default_factory=list)
    verbalAbility: VerbalAbilityEnum
    functionalWordRange: Optional[FunctionalWordRangeEnum] = None
    communicationModality: List[str] = Field(default_factory=list)
    sensoryProfile: SensoryProfile = Field(default_factory=SensoryProfile)
    sensoryPreferences: SensoryDetails = Field(default_factory=SensoryDetails)
    sensoryTriggers: SensoryDetails = Field(default_factory=SensoryDetails)
    sensoryNotes: Optional[Annotated[str, StringConstraints(max_length=500)]] = None
    interests: List[ShortText] = Field(default_factory=list)
    reinforcers: List[ShortText] = Field(default_factory=list)
    preferredFoods: List[ShortText] = Field(default_factory=list)
    preferredActivities: List[ShortText] = Field(default_factory=list)
    primaryEnvironment: List[EnvironmentType] = Field(min_length=1)
    primaryEnvironmentOther: Optional[OtherText] = Field(
        default=None,
        description="If primaryEnvironment includes 'other', state the actual environment here",
    )
    secondaryEnvironment: List[EnvironmentType] = Field(default_factory=list)
    secondaryEnvironmentOther: Optional[OtherText] = Field(
        default=None,
        description="If secondaryEnvironment includes 'other', state the actual environment here",
    )

    @model_validator(mode="after")
    def check_languages_and_environments(self):
        for field in (
            "primaryLanguage",
            "secondaryLanguage",
            "primaryEnvironment",
            "secondaryEnvironment",
        ):
            _require_other(
                "other" in getattr(self, field),
                getattr(self, f"{field}Other"),
                f"{field}Other",
            )
        if set(self.primaryLanguage) & set(self.secondaryLanguage):
            raise ValueError("Languages in primary cannot also be in secondary")
        if set(self.primaryEnvironment) & set(self.secondaryEnvironment):
            raise ValueError("Environments in primary cannot also be in secondary")
        return self


class _LearnerId(BaseModel):
    learner_id: int = Field(ge=1)


class LearnerRecord(LearnerProfile, _LearnerId):
    """A stored learner profile with its id.

    Kept separate from LearnerProfile, which is also the schema the LLM fills in, so the model
    never generates ids. Ids are assigned once and never change, so stories and judge results can
    refer to a learner by id. (_LearnerId is a base class only so learner_id is the first key.)
    """

    @classmethod
    def from_profile(cls, profile: LearnerProfile, learner_id: int) -> "LearnerRecord":
        return cls.model_validate({"learner_id": learner_id, **profile.model_dump()})
