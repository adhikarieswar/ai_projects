import json 
def lambda_handler(event, context): 
    print(f"Received event: {json.dumps(event)}") 
    if event.get('type') == 'url_verification': 
        return { 
            'statusCode': 200, 
            'body': event['challenge'], 
            'headers': { 
                'Content-Type': 'text/plain' 
            } 
        } 
    return { 
        'statusCode': 200, 
        'body': json.dumps({'text': 'Hello from Lambda'}), 
        'headers': { 
            'Content-Type': 'application/json' 
        } 
    } 
