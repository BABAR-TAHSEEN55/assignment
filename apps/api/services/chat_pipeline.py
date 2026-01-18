from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from openai import OpenAI

load_dotenv()


embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
)

vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="lizen",
    embedding=embeddings,
)

query = input("> ")

search_results = vector_db.similarity_search(
    query=query,
    k=4,
)

context = "\n\n".join(
    [
        f"[Page {r.metadata.get('page')}] ({r.metadata.get('type')})\n{r.page_content}"
        for r in search_results
    ]
)


SYSTEM_PROMPT = f"""
You are an AI Tutor for students.

Rules:
- Answer strictly using the provided context.
- If maths equations are involved, explain step-by-step.
- If tables are involved, explain row-wise or column-wise.
- Always mention the page number where the information comes from.
- If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}
"""

client = OpenAI()

chat_completion = client.chat.completions.create(
    model="gpt-4.1-nano",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ],
)

print(f"\nBOT:\n{chat_completion.choices[0].message.content}")
