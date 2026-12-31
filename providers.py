import os
import ollama

PROVIDER = os.getenv("LLM_PROVIDER", "ollama")   # ollama | bedrock | api
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
API_BASE_URL = os.getenv("API_BASE_URL", "")
API_MODEL = os.getenv("API_MODEL", "")
API_KEY = os.getenv("API_KEY", "")

def model_name():
    return {"bedrock": BEDROCK_MODEL_ID, "api": API_MODEL}.get(PROVIDER, OLLAMA_MODEL)

def embed(texts):
    # Embeddings always run locally so stored vectors stay consistent.
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]

def generate(prompt):
    if PROVIDER == "bedrock":
        import boto3
        client = boto3.client("bedrock-runtime", region_name=AWS_REGION)
        r = client.converse(
            modelId=BEDROCK_MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 512, "temperature": 0},
        )
        return r["output"]["message"]["content"][0]["text"]
    if PROVIDER == "api":
        from openai import OpenAI
        client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
        r = client.chat.completions.create(
            model=API_MODEL, temperature=0, max_tokens=2048,
            messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content
    r = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return r["message"]["content"]
