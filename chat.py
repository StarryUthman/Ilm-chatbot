from groq import Groq

client = Groq()
system = {"role": "system", "content": "You are a patient tutor who explains things simply."}
history = []

print("Chat started. Type 'quit' to exit.\n")

while True:
    user = input("You: ")
    if user.lower() == "quit":
        break

    history.append({"role": "user", "content": user})
    print("AI: ", end="", flush=True)

    reply = ""
    stream = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[system] + history,
        stream=True,
    )
    for chunk in stream:
        text = chunk.choices[0].delta.content or ""
        print(text, end="", flush=True)
        reply += text
    print("\n")

    history.append({"role": "assistant", "content": reply})