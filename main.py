from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import uvicorn

from controller.auth_controller import router as auth_router
from controller.chat_controller import router as chat_router
from controller.file_controller import router as file_router
from controller.rag_controller  import router as rag_router

load_dotenv()

app = FastAPI(title="智能文档系统 API", debug=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(file_router)
app.include_router(rag_router)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)