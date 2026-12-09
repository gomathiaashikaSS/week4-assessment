
from pydantic import BaseModel
from typing import List


class ResumeData(BaseModel):
    name: str
    skills: List[str]
    years_experience: int


sample = {
    "name": "Arun Kumar",
    "skills": ["Python", "SQL"],
    "years_experience": 3
}

validated = ResumeData(**sample)

print("Validated output:")
print(validated.model_dump())
