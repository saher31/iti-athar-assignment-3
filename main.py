from dotenv import load_dotenv
import os
from openai import OpenAI


MODEL = "gemini-3.5-flash-lite"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
INPUT_PRICE = 0.30   # $ per 1M tokens
OUTPUT_PRICE = 2.50  # $ per 1M tokens

system_prompt = """
You are a tutor for first-year computer science students
"""
user_prompt = "What is an API, and why do developers use them?"

load_dotenv()

key = os.getenv("GEMINI_API_KEY")
if not key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to the .env file.")

client = OpenAI(
    api_key=key,
    base_url=BASE_URL,
    timeout=60,  # stop with an error instead of hanging if the server is slow
)

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
)

print(response.choices[0].message.content)
print()

usage = response.usage
if usage is None:
    print(f"Model {MODEL} did not return token counts. Try another model.")
else:
    input_tokens = usage.prompt_tokens
    output_tokens = usage.completion_tokens
    total_tokens = usage.total_tokens

    cost = (input_tokens * INPUT_PRICE + output_tokens * OUTPUT_PRICE) / 1_000_000

    print(f"Model:          {MODEL}")
    print(f"Input tokens:   {input_tokens}")
    print(f"Output tokens:  {output_tokens}")
    print(f"Total tokens:   {total_tokens}")
    print(f"Estimated cost: ${cost:.6f}  (about ${cost * 1000:.2f} per 1,000 calls)")
