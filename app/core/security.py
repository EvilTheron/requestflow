import hashlib
import hmac
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

ALGORITHM = "HS256"
SALT = b"requestflow-demo-salt"
bearer_scheme = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), SALT, 100_000).hex()


def verify_password(password: str, password_hash: str) -> bool:
    return hmac.compare_digest(hash_password(password), password_hash)


DEMO_USERS: dict[str, dict] = {
    "operator": {
        "username": "operator",
        "role": "operator",
        "full_name": "Оператор КЦ (Анна)",
        "password_hash": hash_password("operator123"),
    },
    "specialist": {
        "username": "specialist",
        "role": "specialist",
        "full_name": "Специалист профильного отдела (Олег)",
        "password_hash": hash_password("specialist123"),
    },
    "admin": {
        "username": "admin",
        "role": "admin",
        "full_name": "Администратор RequestFlow",
        "password_hash": hash_password("admin123"),
    },
}


def authenticate_user(username: str, password: str) -> dict | None:
    user = DEMO_USERS.get(username)
    if not user or not verify_password(password, user["password_hash"]):
        return None
    return user


def create_access_token(user: dict) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
    payload = {
        "sub": user["username"],
        "role": user["role"],
        "full_name": user["full_name"],
        "exp": exp,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM)


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict:
    if creds is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется авторизация (JWT Bearer токен). Войдите под нужной ролью в шапке.",
        )
    try:
        payload = jwt.decode(creds.credentials, settings.jwt_secret, algorithms=[ALGORITHM])
        return {
            "username": payload["sub"],
            "role": payload["role"],
            "full_name": payload.get("full_name", payload["sub"]),
        }
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Срок действия JWT истёк")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Некорректный JWT-токен")


def require_roles(*allowed_roles: str):
    """Зависимость FastAPI для ролевого контроля доступа (RBAC)."""
    def _checker(user: dict = Depends(get_current_user)) -> dict:
        if user["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Недостаточно прав: ваша роль «{user['role']}», требуется: {', '.join(allowed_roles)}",
            )
        return user
    return _checker