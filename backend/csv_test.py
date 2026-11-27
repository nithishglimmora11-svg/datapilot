import os
import time
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]

def ask(prompt, retries=3):
    for model in MODELS:
        for attempt in range(retries):
            try:
                response = client.models.generate_content(model=model, contents=prompt)
                print(f"[answered by {model}]")
                return response.text
            except errors.ClientError as e:
                print(f"{model} not usable ({e.code}). Trying next model...")
                break
            except Exception as e:
                wait = 2 ** attempt
                print(f"{model} failed ({type(e).__name__}). Retrying in {wait}s...")
                time.sleep(wait)
    raise RuntimeError("All models unavailable. Try again in a few minutes.")




df = pd.read_csv("data.csv")

context = f"""
Columns: {list(df.columns)}
Data types: {df.dtypes.to_string()}
First 5 rows:
{df.head().to_string()}
"""

question = "What are the 3 most interesting things in this dataset?"

print(ask(f"You are a data analyst.\n{context}\nQuestion: {question}"))