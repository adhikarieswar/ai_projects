"""
Process and manage WhatsApp Q&A documents for Laukii Phones with AWS Bedrock integration
"""
import json
import re
import os
import boto3
import uuid
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class QAEntry:
    """Single Q&A entry"""
    id: str
    question: str
    answer: str
    category: str
    keywords: List[str] = field(default_factory=list)
    relevance_score: float = 0.0
    metadata: Dict = field(default_factory=dict)


class LaukiiKnowledgeBase:
    """Process and manage WhatsApp Q&A documents with AWS Bedrock integration"""

    def __init__(self, region: str = "us-east-1"):
        self.qa_pairs = self._extract_from_whatsapp()
        self.categories = self._categorize_qa()
        self.region = region
        self.bedrock_agent = None
        self.s3_client = None

    def _initialize_aws_clients(self):
        """Initialize AWS clients if needed"""
        if not self.bedrock_agent:
            self.bedrock_agent = boto3.client('bedrock-agent', region_name=self.region)
        if not self.s3_client:
            self.s3_client = boto3.client('s3', region_name=self.region)

    def _extract_from_whatsapp(self) -> List[QAEntry]:
        """Extract Q&A from your WhatsApp images text"""

        # QUESTIONS from your image (Section A)
        questions = [
            "How do I check my data balance?",
            "How do I upgrade my plan?",
            "What is the billing cycle for postpaid?",
            "How do I pay my bill?",
            "Are international roaming packs available?",
            "How do I activate international roaming?",
            "Does Laukii Phones throttle speeds after data limits?",
            "Can I share data with family members?",
            "How do I report network issues?",
            "What should I do if my SIM is lost?",
            "Is SIM replacement chargeable?",
            "Does Laukii Phones support VoLTE?",
            "Does Laukii Phones support WiFi Calling?",
            "How do I enable WiFi Calling?",
            "What plans do Laukii Phones offer?",
            "How do I activate a new SIM?",
            "How long does activation take?",
            "Does Laukii Phones support eSIM?",
            "How do I switch from physical SIM to eSIM?"
        ]

        # ANSWERS from your image (Section B)
        answers = [
            "Check data balance in the app dashboard or use USSD *123# when mobile data is unavailable.",
            "Select an eligible higher-tier plan in the app. System recalculates prorated charges, locks the new plan for the next billing cycle, and adjusts data and voice limits at cycle start.",
            "Billing begins on the customer's activation date and repeats every 30 days. Overages, roaming usage, and addons reflect in the next invoice with itemized entries.",
            "Supported methods include UPI, credit/debit cards, net-banking, and autopay. Autopay triggers on invoice generation to avoid service interruption for overdue accounts.",
            "Roaming packs cover APAC, EU, Middle East, and Americas. Each pack specifies data caps, voice allowances, validity periods, and country-specific restrictions.",
            "Purchase a region-specific roaming pack and enable roaming in device settings. System pushes roaming credentials to the visited network within minutes.",
            "Yes. Once the plan's fair-usage data limit is exceeded, speeds drop to the published throttle rate. Full speed renewal or purchase of a data addon.",
            "Family plans allow a single data pool managed by the primary account holder. Allocation can be set per month or real-time usage.",
            "File a ticket in the app specifying location, timestamps, and issue type. The diagnostic engine runs automated forwarding the case to field teams.",
            "Block the SIM through the account portal to disable all network access. Request a replacement after verifying unauthorized usage.",
            "Yes. Replacement fees cover SIM provisioning, KYC validation, and backend reprofiling. Charges differ by required upper limit.",
            "VoLTE is enabled for devices certified on Laukii Phones' IMS network. High-definition calling activates automatically.",
            "Supported for most current smartphones. Calls route through secure IMS tunnels when cellular coverage is weak.",
            "Enable Wi-Fi Calling in device network settings and connect to a stable WiFi network. The device registers with the IMS server once authentication succeeds.",
            "Prepaid, postpaid, family, enterprise, and data-only plans. Each tier defines fixed data limits, voice allowances, roaming eligibility, renewal rules, and add-on compatibility.",
            "Insert the SIM, complete KYC with government-issued ID, verify phone number ownership, and restart the device. Network registration finishes once identity and address checks clear.",
            "Activation completes within 30 minutes in most regions. Delays occur only when KYC verification needs manual review or when the device fails to register on a supported band.",
            "Supported on devices that follow GSMA eSIM standards. Provisioning occurs through the Laukii Phones portal, which issues a single-use QR profile tied to the account.",
            "Authenticate in the portal, request conversion, validate identity, and scan the generated QR on the device. The physical SIM deactivates immediately after profile installation."
        ]

        # Create Q&A pairs
        qa_pairs = []
        for i, (question, answer) in enumerate(zip(questions, answers)):
            category = self._categorize_question(question)
            keywords = self._extract_keywords(question)

            qa_pairs.append(QAEntry(
                id=f"qa_{i + 1:03d}",
                question=question,
                answer=answer,
                category=category,
                keywords=keywords,
                metadata={
                    "created_date": datetime.now().isoformat(),
                    "source": "whatsapp_qna",
                    "language": "en",
                    "priority": "high" if any(
                        word in question.lower() for word in ['lost', 'emergency', 'issue']) else "normal"
                }
            ))

        return qa_pairs

    def _categorize_question(self, question: str) -> str:
        """Categorize questions"""
        question_lower = question.lower()

        if any(word in question_lower for word in ['balance', 'data', 'usage']):
            return 'account'
        elif any(word in question_lower for word in ['bill', 'payment', 'cycle']):
            return 'billing'
        elif any(word in question_lower for word in ['roaming', 'international']):
            return 'roaming'
        elif any(word in question_lower for word in ['sim', 'lost', 'replacement', 'esim', 'activate']):
            return 'sim_services'
        elif any(word in question_lower for word in ['wifi', 'volte', 'network', 'throttle']):
            return 'network'
        elif any(word in question_lower for word in ['plan', 'upgrade', 'share', 'family']):
            return 'plans'
        else:
            return 'general'

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text"""
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        # Filter common words
        stop_words = {'how', 'do', 'i', 'what', 'is', 'the', 'my', 'a', 'an', 'to', 'for', 'with', 'does', 'are'}
        return [word for word in words if word not in stop_words]

    def _categorize_qa(self) -> Dict[str, List[QAEntry]]:
        """Organize Q&A by category"""
        categories = {}
        for qa in self.qa_pairs:
            if qa.category not in categories:
                categories[qa.category] = []
            categories[qa.category].append(qa)
        return categories

    def search(self, query: str, top_k: int = 5) -> List[QAEntry]:
        """Search for relevant Q&A"""
        query_lower = query.lower()
        query_keywords = self._extract_keywords(query_lower)

        results = []

        for qa in self.qa_pairs:
            score = 0

            # 1. Check keyword matches
            for keyword in query_keywords:
                if keyword in ' '.join(qa.keywords).lower():
                    score += 2
                if keyword in qa.question.lower():
                    score += 1.5
                if keyword in qa.answer.lower():
                    score += 1

            # 2. Check category match
            if qa.category in query_lower:
                score += 1

            if score > 0:
                qa.relevance_score = score
                results.append(qa)

        # Sort by relevance and return top k
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results[:top_k]

    def get_by_category(self, category: str) -> List[QAEntry]:
        """Get all Q&A for a category"""
        return self.categories.get(category, [])

    def get_all(self) -> List[QAEntry]:
        """Get all Q&A pairs"""
        return self.qa_pairs

    def export_for_aws_bedrock(self, output_dir: str = "bedrock_documents") -> str:
        """Export Q&A as text files for AWS Bedrock ingestion"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for qa in self.qa_pairs:
            # Create a text file with Q&A content
            content = f"""QUESTION: {qa.question}

ANSWER: {qa.answer}

CATEGORY: {qa.category}
KEYWORDS: {', '.join(qa.keywords)}
SOURCE: WhatsApp Q&A
ID: {qa.id}
CREATED: {qa.metadata.get('created_date', datetime.now().isoformat())}
"""

            # Save as text file
            filename = f"{qa.id}.txt"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)

        # Also create a summary file
        summary_path = os.path.join(output_dir, "_SUMMARY.txt")
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f"Laukii Phones WhatsApp Q&A Knowledge Base\n")
            f.write(f"Total Q&A pairs: {len(self.qa_pairs)}\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write(f"Categories: {len(self.categories)}\n\n")
            for category, items in self.categories.items():
                f.write(f"- {category}: {len(items)} questions\n")

        print(f"✅ Exported {len(self.qa_pairs)} documents to '{output_dir}/'")
        return output_dir

    def upload_to_s3(self, local_dir: str, bucket_name: str) -> bool:
        """Upload documents to S3 for Bedrock Knowledge Base"""
        self._initialize_aws_clients()

        try:
            # Check if bucket exists, create if not
            try:
                self.s3_client.head_bucket(Bucket=bucket_name)
            except:
                self.s3_client.create_bucket(
                    Bucket=bucket_name,
                    CreateBucketConfiguration={'LocationConstraint': self.region}
                )
                print(f"📦 Created S3 bucket: {bucket_name}")

            uploaded_count = 0
            for filename in os.listdir(local_dir):
                if filename.endswith('.txt'):
                    filepath = os.path.join(local_dir, filename)
                    s3_key = f"laukii-knowledge-base/{filename}"

                    self.s3_client.upload_file(filepath, bucket_name, s3_key)
                    uploaded_count += 1
                    print(f"   📤 Uploaded: {filename}")

            print(f"✅ Successfully uploaded {uploaded_count} files to s3://{bucket_name}/laukii-knowledge-base/")
            return True

        except Exception as e:
            print(f"❌ Error uploading to S3: {str(e)}")
            return False

    def create_bedrock_knowledge_base(self, bucket_name: str, collection_arn: str,
                                      role_arn: str = None) -> Optional[str]:
        """Create AWS Bedrock Knowledge Base"""
        self._initialize_aws_clients()

        try:
            if not role_arn:
                # Try to get account ID and create default role ARN
                sts_client = boto3.client('sts', region_name=self.region)
                account_id = sts_client.get_caller_identity()['Account']
                role_arn = f"arn:aws:iam::{account_id}:role/AmazonBedrockExecutionRoleForAgents"

            kb_name = f"Laukii-Phones-KB-{datetime.now().strftime('%Y%m%d-%H%M')}"

            response = self.bedrock_agent.create_knowledge_base(
                name=kb_name,
                description="Knowledge base for Laukii Phones WhatsApp customer support",
                roleArn=role_arn,
                knowledgeBaseConfiguration={
                    "type": "VECTOR",
                    "vectorKnowledgeBaseConfiguration": {
                        "embeddingModelArn": f"arn:aws:bedrock:{self.region}::foundation-model/amazon.nova-2-multimodal-embeddings-v1:0"
                    }
                },
                storageConfiguration={
                    "type": "OPENSEARCH_SERVERLESS",
                    "opensearchServerlessConfiguration": {
                        "collectionArn": collection_arn,
                        "vectorIndexName": "laukii-kb-index",
                        "fieldMapping": {
                            "metadataField": "metadata",
                            "textField": "text",
                            "vectorField": "vector"
                        }
                    }
                },
                dataSourceConfiguration={
                    "type": "S3",
                    "s3Configuration": {
                        "bucketArn": f"arn:aws:s3:::{bucket_name}",
                        "inclusionPrefixes": ["laukii-knowledge-base/"]
                    }
                }
            )

            kb_id = response['knowledgeBase']['knowledgeBaseId']
            print(f"✅ Created Bedrock Knowledge Base: {kb_id}")
            print(f"   Name: {kb_name}")
            print(f"   Status: {response['knowledgeBase']['status']}")

            return kb_id

        except Exception as e:
            print(f"❌ Error creating Knowledge Base: {str(e)}")
            return None

    def sync_knowledge_base(self, kb_id: str) -> bool:
        """Sync/ingest data into an existing Knowledge Base"""
        self._initialize_aws_clients()

        try:
            response = self.bedrock_agent.start_ingestion_job(
                knowledgeBaseId=kb_id,
                dataSourceId=self._get_data_source_id(kb_id)
            )

            job_id = response['ingestionJob']['ingestionJobId']
            print(f"✅ Started ingestion job: {job_id}")

            # Wait for completion (simplified)
            import time
            for i in range(10):
                status = self.bedrock_agent.get_ingestion_job(
                    knowledgeBaseId=kb_id,
                    dataSourceId=self._get_data_source_id(kb_id),
                    ingestionJobId=job_id
                )
                job_status = status['ingestionJob']['status']
                print(f"   Ingestion status: {job_status}")

                if job_status in ['COMPLETE', 'FAILED']:
                    break

                time.sleep(5)

            return job_status == 'COMPLETE'

        except Exception as e:
            print(f"❌ Error syncing Knowledge Base: {str(e)}")
            return False

    def _get_data_source_id(self, kb_id: str) -> str:
        """Get the data source ID for a Knowledge Base"""
        try:
            response = self.bedrock_agent.get_knowledge_base(knowledgeBaseId=kb_id)
            return response['knowledgeBase']['dataSourceId']
        except:
            # Fallback: list data sources
            response = self.bedrock_agent.list_data_sources(knowledgeBaseId=kb_id)
            if response['dataSourceSummaries']:
                return response['dataSourceSummaries'][0]['dataSourceId']
            raise

    def list_knowledge_bases(self):
        """List all Bedrock Knowledge Bases"""
        self._initialize_aws_clients()

        try:
            response = self.bedrock_agent.list_knowledge_bases()
            print(f"📚 Found {len(response.get('knowledgeBaseSummaries', []))} Knowledge Bases:")

            for kb in response.get('knowledgeBaseSummaries', []):
                print(f"   - {kb['name']} ({kb['knowledgeBaseId']})")
                print(f"     Status: {kb.get('status', 'UNKNOWN')}")
                print(f"     Updated: {kb.get('updatedAt', 'N/A')}")
                print()

            return response.get('knowledgeBaseSummaries', [])

        except Exception as e:
            print(f"❌ Error listing Knowledge Bases: {str(e)}")
            return []

    def to_json(self, filepath: str = "knowledge_base.json"):
        """Export to JSON file"""
        data = {
            "qa_pairs": [
                {
                    "id": qa.id,
                    "question": qa.question,
                    "answer": qa.answer,
                    "category": qa.category,
                    "keywords": qa.keywords,
                    "metadata": qa.metadata
                }
                for qa in self.qa_pairs
            ],
            "categories": {
                cat: [qa.id for qa in qas]
                for cat, qas in self.categories.items()
            },
            "summary": {
                "total_qa": len(self.qa_pairs),
                "categories": len(self.categories),
                "generated": datetime.now().isoformat(),
                "region": self.region
            }
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"📄 Knowledge base exported to {filepath}")
        return filepath

    def print_summary(self):
        """Print summary of knowledge base"""
        print(f"📚 Laukii Knowledge Base Summary")
        print(f"   Region: {self.region}")
        print(f"   Total Q&A pairs: {len(self.qa_pairs)}")
        print(f"   Categories: {len(self.categories)}")
        for category, items in self.categories.items():
            print(f"   - {category}: {len(items)} questions")
        print()


# Main execution and helper functions
def setup_complete_knowledge_base():
    """Complete setup function for testing"""
    print("🚀 Setting up Laukii Knowledge Base for AWS Bedrock")
    print("=" * 50)

    # Initialize knowledge base
    kb = LaukiiKnowledgeBase(region="us-east-1")
    kb.print_summary()

    # Test search
    print("🔍 Testing search functionality:")
    test_queries = ["data balance", "roaming", "lost SIM", "wifi calling"]
    for query in test_queries:
        results = kb.search(query, top_k=2)
        print(f"   Query: '{query}' → Found {len(results)} results")
        for result in results:
            print(f"     - {result.question[:50]}... (Score: {result.relevance_score:.1f})")
    print()

    # Export to JSON
    kb.to_json()

    # Export for Bedrock
    docs_dir = kb.export_for_aws_bedrock()

    print("\n📋 Next steps:")
    print("1. Create an S3 bucket: aws s3 mb s3://laukii-kb-YYYYMMDD --region us-east-1")
    print("2. Upload documents: aws s3 sync bedrock_documents/ s3://laukii-kb-YYYYMMDD/laukii-knowledge-base/")
    print("3. Create OpenSearch Serverless collection (if not exists)")
    print("4. Run: kb.upload_to_s3('bedrock_documents', 'your-bucket-name')")
    print("5. Run: kb.create_bedrock_knowledge_base('your-bucket-name', 'your-collection-arn')")

    return kb


def quick_test():
    """Quick test function"""
    kb = LaukiiKnowledgeBase()

    # Test 1: Search
    query = "How to check data usage?"
    print(f"Test search for: '{query}'")
    results = kb.search(query)

    if results:
        print(f"Top result: {results[0].question}")
        print(f"Answer: {results[0].answer[:100]}...")
    else:
        print("No results found")

    # Test 2: Export
    kb.export_for_aws_bedrock()
    print(f"\nExported {len(kb.qa_pairs)} Q&A pairs")


if __name__ == "__main__":
    # Run quick test
    quick_test()

    # Or run complete setup
    # setup_complete_knowledge_base()