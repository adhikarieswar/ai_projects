"""
AWS Bedrock Agent for Laukii Phones WhatsApp Support
Simplified version for AWS Bedrock deployment
"""
import os
import json
import boto3
from typing import Dict, Any, List
from datetime import datetime

# Disable sentence-transformers if not available
try:
    from sentence_transformers import SentenceTransformer

    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


class LaukiiBedrockAgent:
    """AWS Bedrock compatible agent for Laukii Phones"""

    def __init__(self, region="us-east-1"):
        self.region = region
        self.bedrock_runtime = boto3.client('bedrock-runtime', region_name=region)
        self.bedrock_agent = boto3.client('bedrock-agent', region_name=region)

        # Local Q&A knowledge (fallback if no Bedrock KB)
        self.local_knowledge = self._load_local_knowledge()

        # Initialize embedding model if available
        self.embedding_model = None
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                print("✅ Local embedding model loaded")
            except:
                print("⚠️  Could not load embedding model")

        print(f"🤖 Laukii Bedrock Agent initialized (Region: {region})")

    def _load_local_knowledge(self) -> Dict:
        """Load local knowledge base as fallback"""
        return {
            "qa_pairs": [
                {
                    "question": "How do I check my data balance?",
                    "answer": "Check data balance in the app dashboard or use USSD *123# when mobile data is unavailable.",
                    "category": "account"
                },
                {
                    "question": "How do I upgrade my plan?",
                    "answer": "Select an eligible higher-tier plan in the app. System recalculates prorated charges, locks the new plan for the next billing cycle.",
                    "category": "plans"
                },
                {
                    "question": "What is the billing cycle for postpaid?",
                    "answer": "Billing begins on the customer's activation date and repeats every 30 days.",
                    "category": "billing"
                },
                {
                    "question": "How do I pay my bill?",
                    "answer": "Supported methods include UPI, credit/debit cards, net-banking, and autopay.",
                    "category": "billing"
                },
                {
                    "question": "Are international roaming packs available?",
                    "answer": "Roaming packs cover APAC, EU, Middle East, and Americas.",
                    "category": "roaming"
                },
                {
                    "question": "What should I do if my SIM is lost?",
                    "answer": "Block the SIM through the account portal to disable all network access. Request a replacement after verifying unauthorized usage.",
                    "category": "sim_services"
                }
            ]
        }

    def search_local_knowledge(self, query: str, top_k: int = 3) -> List[Dict]:
        """Simple keyword search in local knowledge"""
        query_lower = query.lower()
        results = []

        for qa in self.local_knowledge["qa_pairs"]:
            score = 0

            # Simple keyword matching
            for word in query_lower.split():
                if word in qa["question"].lower():
                    score += 2
                if word in qa["answer"].lower():
                    score += 1

            if score > 0:
                qa_copy = qa.copy()
                qa_copy["score"] = score
                results.append(qa_copy)

        # Sort by score
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def invoke_bedrock_model(self, prompt: str, model_id: str = "amazon.nova-micro-v1:0") -> str:
        """Invoke AWS Bedrock foundation model"""
        try:
            # Format for Claude or other models
            if "claude" in model_id.lower():
                body = json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 1000,
                    "messages": [{"role": "user", "content": prompt}]
                })
            elif "nova" in model_id.lower():
                body = json.dumps({
                    "prompt": prompt,
                    "max_tokens": 1000,
                    "temperature": 0.7
                })
            else:
                # Default format
                body = json.dumps({
                    "inputText": prompt,
                    "textGenerationConfig": {
                        "maxTokenCount": 1000,
                        "temperature": 0.7,
                        "topP": 0.9
                    }
                })

            response = self.bedrock_runtime.invoke_model(
                modelId=model_id,
                body=body,
                contentType="application/json"
            )

            response_body = json.loads(response['body'].read())

            # Parse response based on model
            if "claude" in model_id.lower():
                return response_body.get("content", [{}])[0].get("text", "")
            elif "nova" in model_id.lower():
                return response_body.get("output", {}).get("text", "")
            elif "completion" in response_body:
                return response_body.get("completion", "")
            elif "generated_text" in response_body:
                return response_body.get("generated_text", "")
            else:
                # Try to extract text from response
                return str(response_body).split('"')[-2] if '"' in str(response_body) else str(response_body)

        except Exception as e:
            print(f"❌ Error invoking Bedrock model: {str(e)}")
            return f"Error: Could not generate response. {str(e)}"

    def query_bedrock_knowledge_base(self, kb_id: str, query: str) -> Dict:
        """Query an existing Bedrock Knowledge Base"""
        try:
            response = self.bedrock_agent.retrieve(
                knowledgeBaseId=kb_id,
                retrievalQuery={
                    "text": query
                },
                retrievalConfiguration={
                    "vectorSearchConfiguration": {
                        "numberOfResults": 5
                    }
                }
            )

            results = []
            for retrieval_result in response.get("retrievalResults", []):
                results.append({
                    "content": retrieval_result.get("content", {}).get("text", ""),
                    "score": retrieval_result.get("score", 0),
                    "metadata": retrieval_result.get("metadata", {})
                })

            return {
                "success": True,
                "results": results,
                "count": len(results)
            }

        except Exception as e:
            print(f"⚠️  Could not query KB {kb_id}: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "results": []
            }

    def process_with_bedrock(self, query: str, kb_id: str = None) -> Dict[str, Any]:
        """Process query using AWS Bedrock"""
        print(f"🔍 Processing with Bedrock: '{query[:50]}...'")

        context_text = ""

        # Try to use Knowledge Base if available
        if kb_id:
            kb_result = self.query_bedrock_knowledge_base(kb_id, query)
            if kb_result["success"] and kb_result["results"]:
                context_text = "**Knowledge Base Context:**\n"
                for i, result in enumerate(kb_result["results"][:3]):
                    context_text += f"{i + 1}. {result['content'][:200]}...\n\n"

        # Fallback to local knowledge
        if not context_text:
            local_results = self.search_local_knowledge(query)
            if local_results:
                context_text = "**Relevant Information:**\n"
                for i, result in enumerate(local_results[:3]):
                    context_text += f"{i + 1}. Q: {result['question']}\n   A: {result['answer'][:100]}...\n\n"

        # Prepare prompt
        prompt = f"""You are Laukii Phones customer support agent.

{context_text if context_text else "No specific context available. Use your general knowledge about telecom services."}

Customer Question: {query}

Guidelines:
1. Be professional, concise, and helpful
2. If you don't know, say so and suggest contacting support
3. Keep responses under 3-4 sentences
4. Use simple, clear language

Response:"""

        # Invoke Bedrock model
        response_text = self.invoke_bedrock_model(prompt)

        # Calculate confidence
        confidence = 0.7 if context_text else 0.3

        return {
            "query": query,
            "response": response_text,
            "confidence": confidence,
            "has_context": bool(context_text),
            "timestamp": datetime.now().isoformat()
        }

    def format_whatsapp_response(self, result: Dict) -> str:
        """Format response for WhatsApp"""
        timestamp = datetime.now().strftime("%H:%M")

        if result["confidence"] < 0.4:
            return f"""🤖 *Laukii Support* [{timestamp}]

{result['response']}

⚠️ *Confidence: Low*
📞 *Contact:* support@laukiiphones.com | 1-800-LAUKII"""
        else:
            return f"""🤖 *Laukii Support* [{timestamp}]

{result['response']}

💡 *Tip:* Download our app for more features!"""


# AWS Lambda Handler for Bedrock Agent
def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    AWS Lambda handler for Bedrock Agent
    Expected event format from Bedrock:
    {
        "inputText": "customer question",
        "sessionState": {
            "sessionAttributes": {},
            "promptSessionAttributes": {}
        }
    }
    """
    print(f"📥 Event received: {json.dumps(event, indent=2)[:500]}")

    try:
        # Extract query from event
        if "inputText" in event:
            query = event["inputText"]
        elif "prompt" in event:
            query = event["prompt"]
        elif "query" in event:
            query = event["query"]
        else:
            return {
                "messageVersion": "1.0",
                "response": {
                    "text": "No query provided. Please ask a question."
                }
            }

        # Initialize agent
        agent = LaukiiBedrockAgent(region="us-east-1")

        # Check for Knowledge Base ID in environment or event
        kb_id = os.environ.get("KNOWLEDGE_BASE_ID") or event.get("sessionState", {}).get("sessionAttributes", {}).get(
            "knowledgeBaseId")

        # Process query
        result = agent.process_with_bedrock(query, kb_id)

        # Format response
        whatsapp_response = agent.format_whatsapp_response(result)

        # Return Bedrock-compatible response
        return {
            "messageVersion": "1.0",
            "response": {
                "text": whatsapp_response,
                "type": "plaintext"
            },
            "sessionState": {
                "sessionAttributes": {
                    "confidence": str(result["confidence"]),
                    "hasContext": str(result["has_context"])
                },
                "promptSessionAttributes": {}
            }
        }

    except Exception as e:
        print(f"❌ Error in handler: {str(e)}")
        import traceback
        traceback.print_exc()

        return {
            "messageVersion": "1.0",
            "response": {
                "text": f"I'm having trouble processing your request. Please try again or contact support@laukiiphones.com"
            }
        }


# For local testing
if __name__ == "__main__":
    print("🧪 Testing Laukii Bedrock Agent...")

    # Create agent
    agent = LaukiiBedrockAgent()

    # Test queries
    test_queries = [
        "How do I check my data balance?",
        "What if my SIM is lost?",
        "How to enable WiFi calling?",
        "What are your international roaming options?"
    ]

    for query in test_queries:
        print(f"\n{'=' * 60}")
        print(f"Query: {query}")

        # Process without KB (using local knowledge)
        result = agent.process_with_bedrock(query)

        print(f"Confidence: {result['confidence']:.0%}")
        print(f"Response: {result['response'][:150]}...")

        # Format for WhatsApp
        whatsapp = agent.format_whatsapp_response(result)
        print(f"\nWhatsApp format:\n{whatsapp[:200]}...")

    print("\n✅ Agent ready for AWS Bedrock deployment!")