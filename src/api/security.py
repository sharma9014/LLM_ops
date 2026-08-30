import os
from dotenv import load_dotenv

from fastapi import HTTPException, status, Header

def required_admin_key(x_admin_key: str | None = Header(default=None)):
    admin_key  = os.environ.get("ADMIN_API_KEY")

    if not admin_key or not x_admin_key or admin_key != x_admin_key:
        HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                      detail="Invalid or missing admin API key")