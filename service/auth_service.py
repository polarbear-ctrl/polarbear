from model.user_db import UserDB


class AuthService:
    """
    用户认证业务层。
    封装登录验证和注册校验逻辑，返回统一响应格式。
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.user_db = UserDB()
        return cls._instance

    def login(self, username: str, password: str) -> dict:
        user = self.user_db.get_user_by_credentials(username, password)
        if not user:
            return {"code": 401, "message": "用户名或密码错误", "data": None}
        return {"code": 200, "message": "登录成功", "data": user}

    def register(self, username: str, password: str) -> dict:
        if not username.strip():
            return {"code": 400, "message": "用户名不能为空", "data": None}
        if not password:
            return {"code": 400, "message": "密码不能为空", "data": None}
        success = self.user_db.create_user(username.strip(), password)
        if not success:
            return {"code": 409, "message": "用户名已被注册", "data": None}
        return {"code": 200, "message": "注册成功", "data": None}