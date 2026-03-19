"""
Local Sentence Transformer - Fixed for QAEntry objects
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

"""
AWS DEPLOYMENT VERSION - No heavy dependencies
"""
import json
import math
from typing import List, Dict, Any

# Disable sentence-transformers for AWS
SENTENCE_TRANSFORMERS_AVAILABLE = False


class AWSEmbeddings:
    """AWS-compatible embeddings without numpy"""

    def __init__(self, use_aws_bedrock=False):
        self.dimensions = 128
        self.use_aws_bedrock = use_aws_bedrock

        if use_aws_bedrock:
            try:
                import boto3
                self.bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')
                print("✅ Using AWS Bedrock embeddings")
            except:
                self.use_aws_bedrock = False
                print("⚠️  AWS Bedrock not available, using simple embeddings")
        else:
            print("✅ Using simple keyword embeddings")

    def embed(self, text: str) -> List[float]:
        """Simple embedding without numpy or sentence-transformers"""
        if self.use_aws_bedrock and hasattr(self, 'bedrock'):
            return self._aws_bedrock_embed(text)

        # Simple deterministic embedding
        words = text.lower().split()
        embedding = [0.0] * self.dimensions

        for i, word in enumerate(words[:self.dimensions]):
            # Simple hash-based embedding
            word_hash = abs(hash(word)) % 10000
            embedding[i] = (len(word) * word_hash) / 10000.0

        # Normalize
        norm = math.sqrt(sum(x * x for x in embedding))
        if norm > 0:
            embedding = [x / norm for x in embedding]

        return embedding

    def _aws_bedrock_embed(self, text: str) -> List[float]:
        """Use AWS Bedrock embedding model"""
        try:
            response = self.bedrock.invoke_model(
                modelId="amazon.nova-2-multimodal-embeddings-v1:0",
                body=json.dumps({"inputText": text}),
                contentType="application/json"
            )
            result = json.loads(response['body'].read())
            return result.get("embedding", [])
        except Exception as e:
            print(f"⚠️  AWS Bedrock embedding failed: {e}")
            return self.embed(text)  # Fallback

    def similarity(self, emb1: List[float], emb2: List[float]) -> float:
        """Cosine similarity without numpy"""
        if not emb1 or not emb2:
            return 0.0

        # Ensure same length
        min_len = min(len(emb1), len(emb2))
        emb1 = emb1[:min_len]
        emb2 = emb2[:min_len]

        # Dot product
        dot = sum(a * b for a, b in zip(emb1, emb2))

        # Norms
        norm1 = math.sqrt(sum(a * a for a in emb1))
        norm2 = math.sqrt(sum(b * b for b in emb2))

        if norm1 > 0 and norm2 > 0:
            return dot / (norm1 * norm2)
        return 0.0


class AWSKnowledgeRetriever:
    """Lightweight retriever for AWS deployment"""

    def __init__(self, knowledge_base, use_embeddings=False):
        self.knowledge_base = knowledge_base
        self.embeddings_cache = {}

        if use_embeddings:
            self.embedder = AWSEmbeddings(use_aws_bedrock=True)
            self._precompute_embeddings()
        else:
            self.embedder = None
            print("✅ Using keyword search only")

    def _precompute_embeddings(self):
        """Precompute embeddings"""
        if not self.embedder:
            return

        print("🧠 Computing embeddings...")

        for i, qa in enumerate(self.knowledge_base.qa_pairs[:50]):  # Limit for Lambda
            # Extract data
            if hasattr(qa, '__dict__'):
                qa_data = qa.__dict__
            elif isinstance(qa, dict):
                qa_data = qa
            else:
                continue

            question = qa_data.get('question', '')
            qa_id = qa_data.get('id', f"qa_{i}")

            # Get embedding
            embedding = self.embedder.embed(question)

            self.embeddings_cache[qa_id] = {
                'embedding': embedding,
                'qa': qa_data
            }

        print(f"✅ Computed embeddings for {len(self.embeddings_cache)} items")

    def semantic_search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search - uses embeddings if available, otherwise keyword"""

        if self.embeddings_cache:
            return self._embedding_search(query, top_k)
        else:
            return self._keyword_search(query, top_k)

    def _embedding_search(self, query: str, top_k: int) -> List[Dict]:
        """Search using embeddings"""
        query_embedding = self.embedder.embed(query)

        results = []
        for qa_id, data in self.embeddings_cache.items():
            qa_data = data['qa']

            # Calculate similarity
            similarity = self.embedder.similarity(query_embedding, data['embedding'])

            # Keyword bonus
            keyword_score = self._keyword_match(query, qa_data.get('question', '') + " " + qa_data.get('answer', ''))

            combined_score = (similarity * 0.7) + (keyword_score * 0.3)

            if combined_score > 0.1:  # Threshold
                results.append({
                    'question': qa_data.get('question', ''),
                    'answer': qa_data.get('answer', ''),
                    'category': qa_data.get('category', 'general'),
                    'id': qa_id,
                    'similarity': similarity,
                    'combined_score': combined_score
                })

        results.sort(key=lambda x: x['combined_score'], reverse=True)
        return results[:top_k]

    def _keyword_search(self, query: str, top_k: int) -> List[Dict]:
        """Simple keyword search"""
        query_lower = query.lower()
        results = []

        for qa in self.knowledge_base.qa_pairs[:100]:  # Limit for Lambda
            # Extract data
            if hasattr(qa, '__dict__'):
                qa_data = qa.__dict__
            elif isinstance(qa, dict):
                qa_data = qa
            else:
                continue

            question = qa_data.get('question', '').lower()
            answer = qa_data.get('answer', '').lower()

            # Score
            score = 0
            for word in query_lower.split():
                if len(word) > 3:
                    if word in question:
                        score += 3
                    elif word in answer:
                        score += 1

            if score > 0:
                results.append({
                    'question': qa_data.get('question', ''),
                    'answer': qa_data.get('answer', ''),
                    'score': score,
                    'relevance': min(score / 15, 1.0)
                })

        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]

    def _keyword_match(self, query: str, text: str) -> float:
        """Calculate keyword match"""
        query_words = [w for w in query.lower().split() if len(w) > 2]
        text_lower = text.lower()

        if not query_words:
            return 0.0

        matches = sum(1 for word in query_words if word in text_lower)
        return matches / len(query_words)


# Factory function
def get_retriever(knowledge_base, use_embeddings=False):
    """Get appropriate retriever for environment"""
    return AWSKnowledgeRetriever(knowledge_base, use_embeddings=use_embeddings)

