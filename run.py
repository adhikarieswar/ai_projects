#!/usr/bin/env python3
"""
Main entry point for Laukii WhatsApp Support Agent
"""
import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.agent import LaukiiCustomerSupportAgent
from src.knowledge_base import LaukiiKnowledgeBase


def main():
    """Main function"""
    print("\n" + "=" * 60)
    print("🚀 LAUKII WHATSAPP SUPPORT AGENT")
    print("=" * 60)

    # Check API key
    if not os.getenv("GROQ_API_KEY"):
        print("\n❌ ERROR: GROQ_API_KEY not found!")
        print("Please add to .env file:")
        print("GROQ_API_KEY=your_groq_api_key_here")
        print("\nGet free API key from: https://console.groq.com")
        return

    # Test knowledge base
    print("\n📚 Loading knowledge base...")
    kb = LaukiiKnowledgeBase()
    kb.print_summary()

    # Initialize agent
    print("\n🤖 Initializing agent...")
    agent = LaukiiCustomerSupportAgent()

    # Start interactive chat
    agent.interactive_chat()


def test_queries():
    """Test specific queries"""
    print("\n🧪 Testing predefined queries...")

    agent = LaukiiCustomerSupportAgent()

    test_cases = [
        "How do I check my data balance?",
        "What should I do if I lose my SIM card?",
        "Do you offer international roaming?",
        "How can I enable WiFi calling?",
        "What is the billing cycle?"
    ]

    for query in test_cases:
        print(f"\n{'=' * 50}")
        print(f"📝 Query: {query}")
        result = agent.process_query(query)
        print(f"\n✅ Response length: {len(result['response'])} chars")
        print(f"📊 Confidence: {result['confidence']:.0%}")


if __name__ == "__main__":
    # Run main function
    main()

    # Or run tests
    # test_queries()