import io
import json
from typing import get_args

import pandas as pd
import streamlit as st

import explore
from fabula_dataset.scripts.learner_profile.generate_profiles import (
    MAX_PROFILES,
    default_output_path,
    generate_profiles,
    profiles_to_csv,
    save_profiles_to_csv,
)
from fabula_dataset.types import (
    FunctionalWordRangeEnum,
    GenderEnum,
    LearnerProfileConstraints,
    SensitivityType,
    SensoryProfile,
    VerbalAbilityEnum,
)

UNSET = "Let LLM decide"
MODALITY_SUGGESTIONS = ["speech", "aac", "sign", "gestures", "mixed"]


def enum_select(label: str, enum) -> str | None:
    return st.selectbox(label, [e.value for e in enum], index=None, placeholder=UNSET)


st.title("Experiment: Controlled Learner Profile Generation")
st.markdown("""
            #### Goal: Constrain some parts of Learner Profile schema inorder to assess diversity in LLM-generated synthetic data
            """)

generate_tab, explore_tab = st.tabs(["Generate", "Explore results"])

with generate_tab:
    with st.container(border=True):
        st.write("##### Learner Profile Schema Control")
        st.caption("Anything left blank is decided by the LLM.")

        st.write("**Demographics**")
        age_col, gender_col, nationality_col = st.columns(3)
        with age_col:
            age = st.number_input(
                "Age", min_value=0, max_value=120, value=None, step=1, placeholder=UNSET
            )
        with gender_col:
            gender = enum_select("Gender", GenderEnum)
        with nationality_col:
            nationality = st.text_input("Nationality", max_chars=100, placeholder=UNSET)

        st.write("**Communication**")
        verbal_col, words_col = st.columns(2)
        with verbal_col:
            verbal_ability = enum_select("Verbal ability", VerbalAbilityEnum)
        with words_col:
            word_range = enum_select("Functional word range", FunctionalWordRangeEnum)
        modalities = st.multiselect(
            "Communication modality",
            MODALITY_SUGGESTIONS,
            accept_new_options=True,
            placeholder=UNSET,
        )

        st.write("**Sensory profile**")
        sensory = {}
        sensory_cols = st.columns(2)
        for i, domain in enumerate(SensoryProfile.model_fields):
            with sensory_cols[i % 2]:
                sensory[domain] = st.selectbox(
                    domain.capitalize(),
                    get_args(SensitivityType),
                    index=None,
                    placeholder=UNSET,
                )

        st.divider()
        count = st.number_input(
            "Number of profiles", min_value=1, max_value=MAX_PROFILES, value=10, step=1
        )
        generate = st.button("Generate", type="primary")

    if generate:
        st.session_state.pop("result", None)
        constraints = LearnerProfileConstraints(
            age=age,
            gender=gender,
            nationality=nationality.strip() or None,
            verbalAbility=verbal_ability,
            functionalWordRange=word_range,
            communicationModality=modalities or None,
            sensoryProfile=SensoryProfile(**sensory),
        )

        rejected = []
        with st.status(f"Generating {count} profiles...", expanded=True) as status:
            try:
                profiles = generate_profiles(
                    int(count), constraints, log=st.text, on_rejected=rejected.append
                )
            except Exception as e:
                status.update(label="Generation failed", state="error")
                st.error(str(e))
            else:
                path = default_output_path()
                save_profiles_to_csv(profiles, path)
                path.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "count": len(profiles),
                            "constraints": constraints.fixed_values(),
                            "rejectedProfiles": [
                                p.model_dump(mode="json", exclude_none=True)
                                for p in rejected
                            ],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                st.session_state.result = {"csv": profiles_to_csv(profiles), "path": path}
                status.update(label=f"Generated {len(profiles)} profiles", state="complete")

    if result := st.session_state.get("result"):
        st.success(f"Saved to {result['path']} (constraints in the matching .json file)")
        st.dataframe(
            pd.read_csv(io.StringIO(result["csv"]), dtype=str, keep_default_na=False)
        )
        st.download_button(
            "Download CSV",
            data=result["csv"],
            file_name=result["path"].name,
            mime="text/csv",
        )

with explore_tab:
    explore.render()
