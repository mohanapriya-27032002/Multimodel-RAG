import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

user_input = input("Enter text: ")
prompt = f"""
Return STRICT JSON only. No explanation.

Format:
{{
  "category": "",
  "sentiment": "",
  "priority": ""
}}

Text: {user_input}
"""

response = client.responses.create(
    model="gpt-4.1-mini",
    input=prompt,
    max_output_tokens=200,
    temperature=0
)

# Extract text safely
output_text = response.output[0].content[0].text

print("\nRaw Output:\n", output_text)

# Convert to JSON
try:
    data = json.loads(output_text)
except:
    print("⚠️ Invalid JSON, saving raw output")
    data = {"raw_output": output_text}

# Save to file
with open("output.json", "w") as f:
    json.dump(data, f, indent=4)

print("\n✅ Saved to output.json")