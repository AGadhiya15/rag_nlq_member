from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072

client = OpenAI()

def embed_texts(texts: list[str]) -> list[list[float]]:
 
    if not texts:
        return []
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
    )
    return [d.embedding for d in resp.data]
