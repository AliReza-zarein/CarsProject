from config import EMBEDDING_DIR
from src.database import EmbeddingDatabase
from src.retriever import LogoRetriever


database = EmbeddingDatabase.load(EMBEDDING_DIR)

retriever = LogoRetriever(database)

results = retriever.search_file(
    "test.jpg",
    top_k=10,)

print()

for result in results:

    print(f"{result.score:.3f}    {result.path.name}")