from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.core.security import authenticate_user, create_access_token, get_current_user

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginPayload(BaseModel):
    username: str
    password: str


@router.post("/login")
def login(payload: LoginPayload):
    """Выдаёт JWT-токен для ролей operator / specialist / admin."""
    user = authenticate_user(payload.username, payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль",
        )
    return {
        "access_token": create_access_token(user),
        "token_type": "bearer",
        "username": user["username"],
        "role": user["role"],
        "full_name": user["full_name"],
    }


@router.get("/me")
def me(user: dict = Depends(get_current_user)):
    return user