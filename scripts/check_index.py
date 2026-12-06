from app.vector_store import VectorStore

store = VectorStore()
store.load()

print(store.size)