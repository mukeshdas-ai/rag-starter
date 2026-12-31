import os
import ollama

PROVIDER = os.getenv("LLM_PROVIDER", "ollama")          # "ollama" or "bedrock"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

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
    r = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return r["message"]["content"]
