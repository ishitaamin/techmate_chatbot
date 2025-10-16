# fastapi_app.py
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import asyncio

from agent import TechMateChatAgent

app = FastAPI()
agents = {}  # session_id -> TechMateChatAgent stored
agent_instance = TechMateChatAgent()

class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str
    device: str = "Windows laptop"
    os_name: str = "Windows"

@app.post("/chat")
async def chat(req: ChatRequest):
    # Reuse single agent instance (stateless LLM calls) but rely on SESSION_STORE inside techmate_agent
    # If you want per-user agent, create agents[session_id] = TechMateChatAgent()
    reply = await agent_instance.handle_message(req.message, session_id=req.session_id, device=req.device, os_name=req.os_name)
    return {"reply": reply}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
