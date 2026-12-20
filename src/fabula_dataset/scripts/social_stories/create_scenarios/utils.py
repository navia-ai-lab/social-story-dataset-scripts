from pathlib import Path
import yaml, csv, json

from fabula_dataset.scripts.social_stories.create_scenarios.types import Taxonomy
from fabula_dataset.types import LearnerProfile


def load_taxonomy(path: Path) -> Taxonomy:
    with open(path) as f:
        taxonomy = Taxonomy.model_validate(yaml.safe_load(f))
    return taxonomy


def load_profiles(path: Path) -> list[LearnerProfile]:
    profiles = []
    with path.open(newline="", encoding="utf-8") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            data = {}
            for key, cell in row.items():
                if cell == "":
                    continue
                data[key] = json.loads(cell) if cell.startswith(("[", "{")) else cell
            try:
                profiles.append(LearnerProfile.model_validate(data))
            except ValueError as e:
                raise ValueError(f"{path}:{line_no}: {e}") from e
    return profiles
