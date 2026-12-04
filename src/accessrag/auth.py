"""JWT auth. The user's groups come from the verified token, never from the request.

Locally tokens are HS256 and minted with scripts/mint_token.py. In production the same
code verifies RS256 tokens from Entra ID or Okta using their JWKS endpoint; the `groups`
claim (Entra ID group object ids or names) is what the ACL filter uses.
"""

from functools import lru_cache
from typing import Annotated

import jwt
from fastapi import Depends, Header, HTTPException, status

from accessrag.config import Settings, get_settings
from accessrag.models import Principal


@lru_cache
def _jwks_client(url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(url, cache_keys=True)


def decode_token(token: str, s: Settings) -> Principal:
    if s.jwt_jwks_url:
        key = _jwks_client(s.jwt_jwks_url).get_signing_key_from_jwt(token).key
        algorithms = ["RS256"]
    else:
        key, algorithms = s.jwt_secret, [s.jwt_algorithm]
    claims = jwt.decode(token, key, algorithms=algorithms, audience=s.jwt_audience, issuer=s.jwt_issuer,
                        options={"require": ["exp", "sub", "aud", "iss"]})
    groups = claims.get("groups") or []
    if not isinstance(groups, list) or not all(isinstance(g, str) for g in groups):
        raise jwt.InvalidTokenError("groups claim must be a list of strings")
    tenant = claims.get("tid") or claims.get("tenant")
    if not tenant:
        raise jwt.InvalidTokenError("missing tenant claim")
    return Principal(sub=claims["sub"], tenant=tenant, groups=sorted(set(groups)),
                     admin=s.admin_group in groups)


def current_principal(
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: Annotated[str | None, Header()] = None,
) -> Principal:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token",
                            headers={"WWW-Authenticate": "Bearer"})
    try:
        return decode_token(authorization.split(" ", 1)[1], settings)
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"invalid token: {exc}",
                            headers={"WWW-Authenticate": "Bearer"}) from exc


def require_admin(p: Annotated[Principal, Depends(current_principal)]) -> Principal:
    if not p.admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "admin group required")
    return p
