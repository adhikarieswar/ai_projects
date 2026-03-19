#!/usr/bin/env python3
"""
Test the Laukii Bedrock Agent
"""
import os
import sys
from dotenv import load_dotenv
from src.agent import LaukiiBedrockAgent

# Load environment
load_dotenv()

# Add current directory to path (not 'src')
sys.path.append(os.path.dirname(__file__))


def test_agent_import():
    """Test if we can import the agent"""
    print("🔍 Testing imports...")

    try:
        # Your agent is LaukiiBedrockAgent, not SimpleLaukiiAgent
        from agent import LaukiiBedrockAgent
        print("✅ Imported LaukiiBedrockAgent")
        return LaukiiBedrockAgent
    except ImportError as e:
        print(f"❌ Import failed: {e}")

        # Try without src prefix
        try:
            from agent import LaukiiBedrockAgent
            print("✅ Imported LaukiiBedrockAgent (direct)")
            return LaukiiBedrockAgent
        except ImportError as e2:
            print(f"❌ Direct import also failed: {e2}")
            return None


def test_knowledge_base():
    """Test knowledge base functionality"""
    print("\n🧪 Testing Knowledge Base...")

    try:
        from src.knowledge_base import LaukiiKnowledgeBase

        kb = LaukiiKnowledgeBase()
        print(f"✅ Created knowledge base with {len(kb.qa_pairs)} Q&A pairs")

        queries = [
            "data balance",
            "lost sim",
            "wifi calling",
            "roaming",
            "bill payment"
        ]

        for query in queries:
            results = kb.search(query, top_k=2)
            print(f"\nQuery: '{query}'")
            print(f"  Found: {len(results)} results")
            if results:
                print(f"  Top: {results[0].question[:50]}...")

        # Export test
        kb.to_json("test_knowledge_base.json")
        print(f"\n✅ Knowledge base exported to JSON")
        return True

    except Exception as e:
        print(f"❌ Knowledge base test failed: {e}")
        return False


def test_bedrock_agent():
    """Test LaukiiBedrockAgent (your actual agent)"""
    print("\n🤖 Testing LaukiiBedrockAgent...")

    try:
        # Create agent - CORRECT parameters from your agent.py
        agent = LaukiiBedrockAgent(region="us-east-1")

        test_queries = [
            "How do I check my data balance?",
            "What should I do if my SIM is lost?",
            "How do I enable WiFi calling?",
            "How to upgrade my plan?",
            "What is billing cycle for postpaid?"
        ]

        for query in test_queries:
            print(f"\n{'=' * 60}")
            print(f"Query: {query}")

            # CORRECT method name from your agent.py: process_with_bedrock()
            result = agent.process_with_bedrock(query)  # NOT agent.process()

            print(f"Confidence: {result.get('confidence', 0):.0%}")
            print(f"Has context: {result.get('has_context', False)}")
            print(f"Response: {result.get('response', '')[:150]}...")

        print("\n✅ LaukiiBedrockAgent test completed")
        return True

    except Exception as e:
        print(f"❌ Agent test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_whatsapp_formatting():
    """Test WhatsApp message formatting"""
    print("\n📱 Testing WhatsApp formatting...")

    try:
        agent = LaukiiBedrockAgent(region="us-east-1")

        # Test with a query
        result = agent.process_with_bedrock("How to check data balance?")

        # Test formatting method
        whatsapp_message = agent.format_whatsapp_response(result)

        print(f"✅ WhatsApp formatting works")
        print(f"Message preview:\n{whatsapp_message[:200]}...")

        # Check if it contains WhatsApp formatting
        if "🤖" in whatsapp_message or "*Laukii Support*" in whatsapp_message:
            print("✅ Contains WhatsApp formatting markers")

        return True

    except Exception as e:
        print(f"❌ WhatsApp formatting test failed: {e}")
        return False


def test_lambda_handler():
    """Test Lambda handler simulation"""
    print("\nλ Testing Lambda Handler...")

    try:
        from src.agent import lambda_handler

        test_events = [
            {"inputText": "How to check data balance?"},
            {"prompt": "What if SIM is lost?"},
            {"query": "Tell me about WiFi calling"},
            {"invalid": "test"}  # Should handle gracefully
        ]

        for i, event in enumerate(test_events):
            print(f"\nTest {i + 1}: Event = {event}")
            response = lambda_handler(event, None)

            if "response" in response and "text" in response["response"]:
                text = response["response"]["text"]
                print(f"✅ Response: {text[:100]}...")
            else:
                print(f"⚠️  Unexpected response format: {response}")

        print("\n✅ Lambda handler test completed")
        return True

    except Exception as e:
        print(f"❌ Lambda handler test failed: {e}")
        return False


def main():
    """Main test function"""
    print("🚀 Starting Laukii WhatsApp Agent Tests")
    print("=" * 60)

    tests_passed = 0
    tests_total = 0

    # Test 1: Import check
    print("\n1. Checking imports...")
    agent_class = test_agent_import()
    if agent_class:
        print("✅ Import successful")
        tests_passed += 1
    else:
        print("❌ Import failed")
    tests_total += 1

    # Test 2: Knowledge Base
    print("\n2. Testing knowledge base...")
    tests_total += 1
    if test_knowledge_base():
        tests_passed += 1

    # Test 3: Bedrock Agent
    print("\n3. Testing Bedrock agent...")
    tests_total += 1
    if test_bedrock_agent():
        tests_passed += 1

    # Test 4: WhatsApp Formatting
    print("\n4. Testing WhatsApp formatting...")
    tests_total += 1
    if test_whatsapp_formatting():
        tests_passed += 1

    # Test 5: Lambda Handler
    print("\n5. Testing Lambda handler...")
    tests_total += 1
    if test_lambda_handler():
        tests_passed += 1

    # Summary
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {tests_passed}/{tests_total} passed")

    if tests_passed == tests_total:
        print("✅ All tests passed! Ready for AWS Bedrock deployment.")
    else:
        print(f"⚠️  {tests_total - tests_passed} test(s) failed")
        print("\n💡 Tips:")
        if tests_passed < 2:
            print("  - Check if agent.py is in the same directory")
            print("  - Install required packages: pip install boto3")
            print("  - Ensure AWS credentials are configured")

    return tests_passed == tests_total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

