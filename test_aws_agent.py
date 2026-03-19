#!/usr/bin/env python3
"""
Test the AWS Bedrock Agent with retry logic for throttling
Agent ID: EINBW3YEIW
Knowledge Base ID: TADKLXCN5F
"""
import boto3
import time
import random
from botocore.exceptions import ClientError


def invoke_agent_with_retry(client, agent_id, alias_id, session_id, prompt, max_retries=5):
    """
    Invoke agent with exponential backoff and jitter to handle throttling.
    """
    base_delay = 1  # Start with a 1-second delay

    for attempt in range(max_retries):
        try:
            response = client.invoke_agent(
                agentId=agent_id,
                agentAliasId=alias_id,
                sessionId=session_id,
                inputText=prompt
            )

            # Process the response stream
            answer = ""
            for event in response.get('completion', []):
                if 'chunk' in event:
                    chunk_text = event['chunk']['bytes'].decode('utf-8')
                    answer += chunk_text
                    print(chunk_text, end='', flush=True)

            print("\n✅ Agent invoked successfully.")
            return answer

        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'ThrottlingException':
                if attempt == max_retries - 1:
                    print(f"\n❌ Max retries ({max_retries}) reached. Throttling persists.")
                    raise e

                # Exponential Backoff with Jitter
                wait_time = (base_delay * (2 ** attempt)) + random.uniform(0, 1)
                print(f"\n⚠️  Attempt {attempt + 1} throttled. Retrying in {wait_time:.2f} seconds...")
                time.sleep(wait_time)
            else:
                # For other errors, fail immediately
                print(f"\n❌ Non-retryable error: {error_code}")
                print(f"Error details: {str(e)}")
                raise e


def test_aws_agent():
    """Test the AWS Bedrock agent with throttling handling"""
    print("=" * 60)
    print("🚀 LAUKII WHATSAPP AGENT TEST")
    print("=" * 60)
    print(f"Agent ID: EINBW3YEIW")
    print(f"Knowledge Base: TADKLXCN5F")
    print("-" * 60)

    # Create Bedrock Agent Runtime client
    client = boto3.client('bedrock-agent-runtime', region_name='us-east-1')

    # Test questions from your original 19 Q&A
    test_questions = [
        "How do I check my data balance?",
        "What should I do if my SIM is lost?",
        "How do I enable WiFi calling?",
        "How to upgrade my plan?",
        "What is billing cycle for postpaid?"
    ]

    session_id = "test-session-001"

    for i, question in enumerate(test_questions):
        print(f"\n{'=' * 60}")
        print(f"🔍 Question {i + 1}: {question}")
        print(f"{'=' * 60}")

        try:
            # Use the retry function
            answer = invoke_agent_with_retry(
                client=client,
                agent_id='EINBW3YEIW',
                alias_id='TSTALIASID',
                session_id=session_id,
                prompt=question,
                max_retries=5
            )

            print(f"\n✅ Answer received for question {i + 1}")

        except Exception as e:
            print(f"\n❌ Failed after retries: {str(e)}")
            break

        # Add delay between different questions
        if i < len(test_questions) - 1:
            wait_time = 3
            print(f"\n⏱️  Waiting {wait_time} seconds before next question...")
            time.sleep(wait_time)

    print("\n" + "=" * 60)
    print("🏁 AWS Agent test complete")
    print("=" * 60)


def quick_test():
    """Quick test with single question"""
    print("🚀 Quick Test - Single Question")
    print("=" * 40)

    client = boto3.client('bedrock-agent-runtime', region_name='us-east-1')
    question = "How do I check my data balance?"

    print(f"Question: {question}")
    print("-" * 40)

    try:
        answer = invoke_agent_with_retry(
            client=client,
            agent_id='EINBW3YEIW',
            alias_id='TSTALIASID',
            session_id='quick-test',
            prompt=question,
            max_retries=5
        )
        print("\n✅ Test complete")
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")


if __name__ == "__main__":
    # Choose which test to run
    print("Select test mode:")
    print("1. Full test (multiple questions)")
    print("2. Quick test (single question)")

    choice = input("Enter choice (1 or 2): ").strip()

    if choice == "1":
        test_aws_agent()
    else:
        quick_test()