from fastapi import APIRouter
from pydantic import BaseModel
from service.auth_service import AuthService

router = APIRouter(prefix="/api", tags=["auth"])
_svc   = AuthService()


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    password: str


@router.post("/login")
def login(body: LoginRequest):
    """用户登录，验证用户名和密码，成功返回用户信息"""
    return _svc.login(body.username, body.password)


@router.post("/register")
def register(body: RegisterRequest):
    """用户注册，校验参数后创建账号"""
    return _svc.register(body.username, body.password)