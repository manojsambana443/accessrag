"""Mint a local dev JWT. In production tokens come from Entra ID or Okta instead.

  python scripts/mint_token.py --sub priya --groups hr,all-employees
  python scripts/mint_token.py --sub admin --groups rag-admins,all-employees
"""

import argparse
import os
import time

import jwt

ap = argparse.ArgumentParser()
ap.add_argument("--sub", required=True)
ap.add_argument("--groups", required=True, help="comma separated")
ap.add_argument("--tenant", default="acme")
ap.add_argument("--hours", type=int, default=8)
a = ap.parse_args()
claims = {"sub": a.sub, "tid": a.tenant, "groups": [g for g in a.groups.split(",") if g],
          "aud": "accessrag", "iss": "accessrag-dev", "iat": int(time.time()), "exp": int(time.time()) + a.hours * 3600}
secret = os.getenv("ACCESSRAG_JWT_SECRET", "dev-secret-change-me-use-32-bytes-or-more")
print(jwt.encode(claims, secret, algorithm="HS256"))
