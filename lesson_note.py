import json
from groq import Groq
from pydantic import BaseModel, ValidationError

client = Groq()
MODEL = "openai/gpt-oss-120b"


class LessonNote(BaseModel):
    subject: str
    topic: str
    class_level: str
    duration: str
    objectives: list[str]
    previous_knowledge: str
    materials: list[str]
    teaching_steps: list[str]
    activities: list[str]
    evaluation: list[str]
    assignment: str
    reference_materials: list[str]


def generate(topic: str, class_level: str, retries: int = 2) -> LessonNote:
    schema = json.dumps(LessonNote.model_json_schema())
    messages = [
        {
            "role": "system",
            "content": "You write lesson notes for Nigerian primary school teachers. "
            "Rules: activities must be practical for a classroom with few resources, "
            "safe for children, and never destroy living things or need special equipment. "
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
    tests = [
        ("Parts of a plant", "Primary 4"),
        ("Addition of fractions", "Primary 5"),
        ("Nigerian national symbols", "Primary 3"),
        ("States of matter", "Primary 6"),
        ("Personal hygiene", "Primary 2"),
    ]
    import os
    os.makedirs("outputs", exist_ok=True)
    for i, (topic, level) in enumerate(tests, 1):
        print(f"Generating {i}: {topic}...")
        note = generate(topic, level)
        with open(f"outputs/test_{i}.json", "w", encoding="utf-8") as f:
            f.write(note.model_dump_json(indent=2))
    print("Done. Check the outputs folder.")