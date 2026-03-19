import boto3  
import requests  
from requests_aws4auth import AWS4Auth  
  
REGION = 'us-east-1'  
COLLECTION_HOST = 'zism75jdjqvetpvp4978.us-east-1.aoss.amazonaws.com'  
INDEX_NAME = 'laukii-index'  
CONFIG_FILE = 'create-index.json'  
  
session = boto3.Session()  
credentials = session.get_credentials()  
access_key = credentials.access_key  
secret_key = credentials.secret_key  
session_token = credentials.token  
  
service = 'aoss'  
awsauth = AWS4Auth(access_key, secret_key, REGION, service, session_token=session_token)  
  
url = f'https://{COLLECTION_HOST}/{INDEX_NAME}'  
headers = {'Content-Type': 'application/json'}  
  
with open(CONFIG_FILE, 'r') as f:  
    index_body = f.read()  
  
print(f"Creating index '{INDEX_NAME}'...")  
response = requests.put(url, auth=awsauth, data=index_body, headers=headers)  
  
print(f"Status Code: {response.status_code}")  
print(f"Response: {response.text}") 
