from vector import ingest_paths, get_retriever

print("Starting test_ingest.py")

# create a small sample note
with open("sample_note.txt", "w", encoding="utf-8") as f:
    f.write("This is a small sample note about pizza and restaurants. It mentions toppings like pepperoni and cheese.")

print("Sample note written")

added = ingest_paths(["sample_note.txt"], collection_name="test_notes")
print(f"ingest_paths returned: {added}")

try:
    retriever = get_retriever(collection_name="test_notes", k=3)
    try:
        docs = retriever.get_relevant_documents("pizza")
    except Exception:
        # some vectorstores expose retrieve via invoke
        try:
            docs = retriever.invoke("pizza")
        except Exception:
            docs = []
    print(f"retrieved {len(docs)} documents")
    for i, d in enumerate(docs):
        text = getattr(d, "page_content", str(d))
        print(f"--- doc {i} ---")
        print(text[:300])
except Exception as e:
    print("Failed to get retriever or retrieve documents:", e)
