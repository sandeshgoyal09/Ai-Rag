from pymongo import MongoClient
from typing import List, Dict, Optional
from datetime import datetime
from config import Config
from logger import db_logger as logging

class MongoVectorService:
    def __init__(self):
        self.client = MongoClient(Config.MONGO_URI)
        self.db = self.client[Config.DB_NAME]

        self.chunk_col = self.db[Config.CHUNK_COLLECTION]
        self.image_col = self.db[Config.IMAGE_COLLECTION]
        self.doc_col = self.db[Config.DOCUMENT_COLLECTION]
        self.users_col = self.db[Config.USERS_COLLECTION]
        self.history_col = self.db[Config.HISTORY_COLLECTION]
        
        # Ensure indexes
        self.users_col.create_index("email", unique=True)
        self.history_col.create_index("user_id")

    def insert_document(self, document: Dict):
        return self.doc_col.insert_one(document)

    def insert_chunks(self, chunks: List[Dict]):
        if chunks:
            return self.chunk_col.insert_many(chunks)

    def insert_images(self, images: List[Dict]):
        if images:
            return self.image_col.insert_many(images)

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        num_candidates: int = 100,
        filter_query: Optional[dict] = None
    ):
        """
        Perform vector similarity search on the chunks collection.
        """
        vector_stage = {
            "$vectorSearch": {
                "index": "vector_search",
                "path": "embedding",
                "queryVector": query_embedding,
                "numCandidates": num_candidates,
                "limit": top_k
            }
        }

        if filter_query:
            vector_stage["$vectorSearch"]["filter"] = filter_query

        pipeline = [
            vector_stage,
            {
                "$project": {
                    "_id": 0,
                    "text": 1,
                    "chunk_id": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]

        return list(self.chunk_col.aggregate(pipeline))
        
    def keyword_search(
        self,
        query: str,
        top_k: int = 5,
        filter_query: Optional[dict] = None
    ):
        """
        Perform BM25 keyword search using MongoDB Atlas Search.
        Assumes an Atlas Search index named 'default' exists on the 'text' field.
        """
        search_stage = {
            "$search": {
                "index": "default",
                "text": {
                    "query": query,
                    "path": "text" # Or whatever field contains the document text
                }
            }
        }
        
        if filter_query:
            # If filtering is required, we use the `compound` operator
            # The 'text' search becomes a 'must' clause
            # The 'filter_query' keys become 'filter' clauses (exact match)
            compound_stage = {
                "compound": {
                    "must": [{
                        "text": {
                            "query": query,
                            "path": "text"
                        }
                    }],
                    "filter": []
                }
            }
            
            for key, value in filter_query.items():
                compound_stage["compound"]["filter"].append({
                    "equals": {
                        "path": key,
                        "value": value
                    }
                })
                
            search_stage["$search"] = {
                "index": "default",
                "compound": compound_stage["compound"]
            }

        pipeline = [
            search_stage,
            {
                "$limit": top_k
            },
            {
                "$project": {
                    "_id": 0,
                    "text": 1,
                    "chunk_id": 1,
                    "score": {"$meta": "searchScore"}
                }
            }
        ]
        
        return list(self.chunk_col.aggregate(pipeline))
        
    def get_images_by_ids(self, collection_name: str, image_ids: List[str]) -> Dict[str, str]:
        """
        Retrieve images by their element IDs.
        """
        collection = self.db[collection_name]
        query = {"element_id": {"$in": image_ids}}
        projection = {"_id": 0, "element_id": 1, "image_base64": 1}

        results = collection.find(query, projection)
        return {doc["element_id"]: doc["image_base64"] for doc in results}

    # --- User Auth Methods ---

    def create_user(self, username: str, email: str, hashed_password: str) -> Dict:
        user = {
            "username": username,
            "email": email.lower(),
            "password": hashed_password,
            "created_at": datetime.utcnow()
        }
        result = self.users_col.insert_one(user)
        return {"user_id": str(result.inserted_id), "username": username, "email": email}

    def get_user_by_email(self, email: str) -> Optional[Dict]:
        user = self.users_col.find_one({"email": email.lower()})
        if user:
            user["_id"] = str(user["_id"])
        return user

    # --- Query History Methods ---

    def save_query_history(self, user_id: str, query: str, answer: str, 
                          chunks: List[str], fact_checked: bool = False) -> str:
        record = {
            "user_id": user_id,
            "query": query,
            "answer": answer,
            "retrieved_chunks": chunks,
            "fact_checked": fact_checked,
            "timestamp": datetime.utcnow()
        }
        result = self.history_col.insert_one(record)
        return str(result.inserted_id)

    def get_query_history(self, user_id: str, limit: int = 50) -> List[Dict]:
        results = self.history_col.find(
            {"user_id": user_id},
            {"_id": 0, "user_id": 0}
        ).sort("timestamp", -1).limit(limit)
        return list(results)

    # --- Document Methods ---

    def get_user_documents(self, user_id: str) -> List[Dict]:
        results = self.doc_col.find(
            {"user_id": user_id},
            {"_id": 0, "embedding": 0}
        ).sort("uploaded_at", -1)
        return list(results)

    def close(self):
        self.client.close()