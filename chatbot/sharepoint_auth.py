import msal
import requests
import os
import logging

from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

TENANT_ID = os.getenv("TENANT_ID")
CLIENT_ID = os.getenv("CLIENT_ID")
CLIENT_SECRET = os.getenv("CLIENT_SECRET")
SHAREPOINT_SITE = os.getenv("SHAREPOINT_SITE")  # Just "FIComplianceRepository"
SHAREPOINT_DOMAIN = os.getenv("SHAREPOINT_DOMAIN")  # Just "gmmcoindia0"

# Validate environment variables
if not all([TENANT_ID, CLIENT_ID, CLIENT_SECRET, SHAREPOINT_SITE, SHAREPOINT_DOMAIN]):
    missing = [k for k, v in locals().items() if k.startswith("TENANT") or k.startswith("CLIENT") or k.startswith("SHAREPOINT") and not v]
    logger.error(f"Missing environment variables: {missing}")
    raise ValueError("Required environment variables are missing or empty.")

AUTHORITY = f"https://login.microsoftonline.com/{TENANT_ID}"
SCOPE = ["https://graph.microsoft.com/.default"]

def get_access_token():
    """Retrieve an access token using MSAL client credentials flow."""
    app = msal.ConfidentialClientApplication(
        CLIENT_ID, authority=AUTHORITY, client_credential=CLIENT_SECRET
    )
    logger.info("Attempting to acquire token silently...")
    result = app.acquire_token_silent(SCOPE, account=None)
    
    if not result:
        logger.info("Silent token acquisition failed, attempting client credentials flow...")
        result = app.acquire_token_for_client(scopes=SCOPE)
    
    if "access_token" in result:
        logger.info("Successfully acquired access token.")
        return result["access_token"]
    else:
        error_desc = result.get("error_description", "No error description provided")
        logger.error(f"Authentication failed: {error_desc}")
        raise Exception(f"Authentication failed: {error_desc}")

def get_site_id():
    """Retrieve the site ID for the SharePoint site."""
    token = get_access_token()
    url = f"https://graph.microsoft.com/v1.0/sites/{SHAREPOINT_DOMAIN}.sharepoint.com:/sites/{SHAREPOINT_SITE}"
    headers = {"Authorization": f"Bearer {token}"}
    logger.info(f"Fetching site ID from URL: {url}")
    res = requests.get(url, headers=headers)
    if res.status_code != 200:
        logger.error(f"Failed to fetch site ID: {res.text}")
        raise Exception(f"Failed to fetch site ID: {res.text}")
    return res.json().get("id")

if __name__ == "__main__":
    try:
        token = get_access_token()
        site_id = get_site_id()
        logger.info(f"Access token retrieved: {token[:10]}... (truncated)")
        logger.info(f"Site ID retrieved: {site_id}")
    except Exception as e:
        logger.error(f"Test run failed: {str(e)}")