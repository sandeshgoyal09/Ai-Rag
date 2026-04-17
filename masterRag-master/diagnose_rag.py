import sys
from embedding import get_single_embedding
from db import MongoVectorService


def rag_diagnostic(query: str, user_id: str = None):
    print("\n==============================")
    print("🔎 RAG RETRIEVAL DIAGNOSTIC")
    print("==============================")

    mongo = MongoVectorService()

    # ---------------------------------
    # 1. Check if chunks exist
    # ---------------------------------
    total_chunks = mongo.chunk_col.count_documents({})
    print(f"\n📦 Total chunks in DB: {total_chunks}")

    if total_chunks == 0:
        print("❌ No chunks found. Your ingestion failed.")
        return

    # ---------------------------------
    # 2. Print sample chunk
    # ---------------------------------
    print("\n📄 Sample chunk from DB:")

    sample = mongo.chunk_col.find_one({}, {"text": 1, "user_id": 1, "embedding": 1})

    if not sample:
        print("❌ Could not fetch sample chunk.")
        return

    print("User ID:", sample.get("user_id"))
    print("Embedding dimension:", len(sample["embedding"]))
    print("Text preview:")
    print(sample["text"][:200], "...")

    # ---------------------------------
    # 3. Create query embedding
    # ---------------------------------
    print("\n🧠 Creating query embedding...")

    embedding = get_single_embedding(query)

    print("Query:", query)
    print("Embedding dimension:", len(embedding))
    print("Embedding sample:", embedding[:5])

    # ---------------------------------
    # 4. Vector search WITHOUT filter
    # ---------------------------------
    print("\n🔍 Vector search WITHOUT user filter")

    results = mongo.similarity_search(
        query_embedding=embedding,
        top_k=5
    )

    print(f"Chunks retrieved: {len(results)}")

    for i, r in enumerate(results):
        print("\n------------------------------")
        print(f"Chunk {i+1}")
        print("Score:", r["score"])
        print(r["text"][:300])

    # ---------------------------------
    # 5. BM25 Keyword Search
    # ---------------------------------
    print("\n🔍 BM25 Keyword Search (Atlas Search)")
    try:
        keyword_results = mongo.keyword_search(
            query=query,
            top_k=5,
            filter_query={"user_id": user_id} if user_id else None
        )
        print(f"Chunks retrieved: {len(keyword_results)}")
        for i, r in enumerate(keyword_results):
            print("\n------------------------------")
            print(f"Chunk {i+1}")
            print("Score:", r.get("score"))
            print(r["text"][:300])
    except Exception as e:
        print(f"❌ BM25 Search failed (ensure Atlas Search index 'default' exists): {e}")

    # ---------------------------------
    # 6. Hybrid Search (RRF) test
    # ---------------------------------
    print("\n🔗 Hybrid Search (RRF) Test")
    try:
        top_k = 5
        k_rrf = 60
        rrf_scores = {}
        chunk_map = {}
        
        v_results = mongo.similarity_search(query_embedding=embedding, top_k=top_k*3, filter_query={"user_id": user_id} if user_id else None)
        k_results = mongo.keyword_search(query=query, top_k=top_k*3, filter_query={"user_id": user_id} if user_id else None)
        
        for rank, res in enumerate(v_results, 1):
            cid = res.get("chunk_id", res.get("_id", res["text"][:50]))
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rank + k_rrf)
            chunk_map[cid] = res
            
        for rank, res in enumerate(k_results, 1):
            cid = res.get("chunk_id", res.get("_id", res["text"][:50]))
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rank + k_rrf)
            chunk_map[cid] = res
            
        sorted_cids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        final_hybrid = [chunk_map[cid] for cid in sorted_cids[:top_k]]
        
        print(f"Unique Chunks retreived and ranked: {len(final_hybrid)}")
        for i, r in enumerate(final_hybrid):
            print("\n------------------------------")
            print(f"Rank {i+1} (RRF Score: {rrf_scores[sorted_cids[i]]:.4f})")
            print(r["text"][:300])
    except Exception as e:
         print(f"❌ Hybrid Search failed: {e}")

    print("\n==============================")
    print("✅ Diagnostic finished")
    print("==============================")

    mongo.close()


if __name__ == "__main__":
    query = input("Enter query: ")
    user_id = input("Enter user_id (optional): ").strip()

    if user_id == "":
        user_id = None

    rag_diagnostic(query, user_id)