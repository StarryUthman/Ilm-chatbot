import json
from groq import Groq
from pydantic import BaseModel, ValidationError

client = Groq()
MODEL = "openai/gpt-oss-120b"


class LessonNote(BaseModel):
    subject: str
    topic: str
    class_level: str
    objectives: list[str]
    previous_knowledge: str
    materials: list[str]
    activities: list[str]
    evaluation: list[str]
    assignment: str


def generate(topic: str, class_level: str, retries: int = 2) -> LessonNote:
    schema = json.dumps(LessonNote.model_json_schema())
    messages = [
        {
            "role": "system",
            "content": "You write lesson notes for Nigerian primary school teachers. "
            "Reply with ONLY valid JSON matching this schema: " + schema,
        },
        {"role": "user", "content": f"Topic: {topic}. Class: {class_level}."},
    ]
    for attempt in range(retries + 1):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content
        try:
            return LessonNote.model_validate_json(raw)
        except ValidationError as e:
            print(f"Attempt {attempt + 1} failed validation, retrying...")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Fix these errors and return only JSON: {e}"})
    raise RuntimeError("Could not get a valid lesson note")


if __name__ == "__main__":
    note = generate("Parts of a plant", "Primary 4")
    print(f"{note.topic} ({note.class_level})\n")
    print("Objectives:")
    for o in note.objectives:
        print(" -", o)
    print("\nActivities:")
    for a in note.activities:
        print(" -", a)
    print("\nEvaluation:")
    for q in note.evaluation:
        print(" -", q)