# agent.py
import asyncio
import re
import nest_asyncio
nest_asyncio.apply()  # Fixes "different loop" issue for Streamlit

from typing import Optional
from techmate_agent import (
    start_troubleshooting_session,
    user_feedback,
    SESSION_STORE,
    get_or_create_plan,
    ask_gemini_techmate
)

# ------------------- Intent helpers -------------------
def _is_greeting(text: str) -> bool:
    return bool(re.search(r'\b(hi|hello|hey|good morning|good evening)\b', text, re.I))

def _is_affirmative(text: str) -> bool:
    return bool(re.search(r'\b(yes|worked|fixed|solved|done|success)\b', text, re.I))

def _is_negative(text: str) -> bool:
    return bool(re.search(r'\b(no|not|didn\'t|didnt|failed|did not|still)\b', text, re.I))

def _wants_more_detail(text: str) -> bool:
    return bool(re.search(r'\b(detail|explain|why|how|more|what)\b', text, re.I))

def _is_concept_question(text: str) -> bool:
    return bool(re.search(r'\b(what|who|how|why|define|meaning)\b', text, re.I))

# ------------------- Helper to run async in sync (for Streamlit) -------------------
def run_async(coro):
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)

# ------------------- TechMate Chat Agent -------------------
class TechMateChatAgent:
    def __init__(self):
        pass

    async def handle_message(
        self,
        user_text: str,
        session_id: str = "default",
        device: str = "Windows laptop",
        os_name: str = "Windows"
    ) -> str:
        user_text = user_text.strip()
        session = SESSION_STORE.get(session_id)

        # 1) Greeting
        if _is_greeting(user_text) and not session:
            return ("👋 Hi — I'm TechMate, your troubleshooting assistant. "
                    "Tell me what's wrong with your device and I'll guide you step-by-step.")

        # 2) No active session → start new troubleshooting
        if not session:
            response = await start_troubleshooting_session(session_id, user_text,
                                                           device=device, os_name=os_name)
            return response

        # 3) Affirmative feedback → mark resolved
        if _is_affirmative(user_text):
            user_feedback(session_id, solved=True)
            return (
        "✅ Great! It looks like your issue has been resolved.\n\n"
        "Thank you for contacting TechMate. 😊\n"
        "If you face any other issues, feel free to start a new chat anytime!"
    )

        # 4) Negative feedback → move to next step
        # 4) Negative feedback → move to next step or suggest service
        if _is_negative(user_text):
            plan_data = session.get("plan", {})
            steps = plan_data.get("steps", [])
            current_idx = session.get("current_step_index", 0)

    # If there are more steps left
            if current_idx + 1 < len(steps):
        # Move to next step
                session["current_step_index"] = current_idx + 1
                next_step = steps[current_idx + 1]
                return f"Let's try Step {current_idx + 2} – {next_step['title']}:\n\n{next_step['action']}"

    # All steps exhausted → suggest service
            else:
                user_feedback(session_id, solved=False)
                return (
            "⚠️ Sorry that the steps didn't resolve your issue.\n\n"
            "You can book a slot at your nearest service center for hands-on support.\n"
            "📍 Visit: [Service Center Locator](https://www.google.com/maps/search/service+center+near+me)\n\n"
            "Or start a new chat to try alternative troubleshooting steps."
        )

        if _wants_more_detail(user_text) or _is_concept_question(user_text):
            idx = session.get("current_step_index", 0)
            plan_data = session.get("plan", {})
            steps = plan_data.get("steps", [])

            # Concept question → LLM answer directly
            if _is_concept_question(user_text):
                expanded = await ask_gemini_techmate(
                    {"query": user_text, "device": device, "os": os_name},
                    []  # empty page_snippets
                )
                return expanded.steps[0].action

            # More detail on current step
            else:
                if idx < len(steps):
                    step = steps[idx]
                    expanded = await ask_gemini_techmate(
                        {"query": plan_data.get("issue_summary"), "device": device, "os": os_name},
                        [{"url": "current-step", "excerpt": str(step)}]
                    )
                    return f"**More detail for Step {idx+1} – {step['title']}**:\n\n{expanded.steps[0].action}"
                else:
                    return "No current step found."

        # 6) Treat as new issue query
        response = await start_troubleshooting_session(session_id, user_text,
                                                       device=device, os_name=os_name)
        return response


# ------------------- Async demo -------------------
if __name__ == "__main__":
    async def demo():
        agent = TechMateChatAgent()
        session_id = "demo1"

        print(await agent.handle_message("hi", session_id=session_id))
        print(await agent.handle_message("my wifi keeps dropping", session_id=session_id))
        print(await agent.handle_message("it didn't work", session_id=session_id))
        print(await agent.handle_message("can you explain more", session_id=session_id))
        print(await agent.handle_message("yes, solved", session_id=session_id))

    asyncio.run(demo())
