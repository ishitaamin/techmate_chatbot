import streamlit as st
import asyncio
import datetime
from agent import TechMateChatAgent
import json, os
import nest_asyncio
nest_asyncio.apply() 

st.set_page_config(page_title="TechMate Chat", layout="centered")
st.title("🤖 TechMate — Troubleshooter (Streamlit)")

# Add a short description below the title
st.markdown(
    "💡 **TechMate** is your AI-powered troubleshooting assistant. "
    "It guides you step-by-step to resolve device issues and answers technical questions."
)
def run_async(coro):
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        # No event loop in this thread → create one
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)

# Optional: Persistent storage for previous sessions
SAVE_FILE = "techmate_sessions.json"
if "sessions" not in st.session_state:
    st.session_state.sessions = {}
    if os.path.exists(SAVE_FILE):
        try:
            with open(SAVE_FILE, "r") as f:
                content = f.read().strip()
                if content:
                    st.session_state.sessions = json.loads(content)
                else:
                    st.session_state.sessions = {}
        except json.JSONDecodeError:
            st.warning("⚠️ Session file was corrupted — resetting saved chats.")
            st.session_state.sessions = {}


# Initialize other session states
if "agent" not in st.session_state:
    st.session_state.agent = TechMateChatAgent()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_session" not in st.session_state:
    st.session_state.current_session = None


# ------------------ Sidebar: Device Info ------------------
st.sidebar.header("🖥 Device Info")
device = st.sidebar.text_input("Device", "laptop")
os_name = st.sidebar.selectbox("Operating System", ["Windows", "macOS", "Linux"], index=0)

# ------------------ New Chat Button ------------------
if st.sidebar.button("🔄 New Chat"):
    # Only save if there's an active chat
    if st.session_state.current_session and st.session_state.messages:
        st.session_state.sessions[st.session_state.current_session]["messages"] = st.session_state.messages.copy()
        # Save to disk
        with open(SAVE_FILE, "w") as f:
            json.dump(st.session_state.sessions, f)

    # Start fresh
    st.session_state.messages = []
    st.session_state.current_session = None
    st.success("Started a new chat.")
    st.rerun()

# ------------------ Sidebar: Session Management ------------------
st.sidebar.markdown("---")
st.sidebar.subheader("💬 Previous Sessions")

if st.session_state.sessions:
    for session_id, session_data in list(st.session_state.sessions.items())[::-1]:
        if st.sidebar.button(f"📄 {session_data['title']}", key=f"load_{session_id}"):
            st.session_state.messages = session_data["messages"].copy()
            st.session_state.current_session = session_id
            st.success(f"Loaded chat: {session_data['title']}")
            st.rerun()
else:
    st.sidebar.info("No previous chats yet.")


# ------------------ Display Chat ------------------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# ------------------ Chat Input ------------------
user_input = st.chat_input("Describe your problem or reply...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    agent: TechMateChatAgent = st.session_state.agent
    with st.chat_message("assistant"):
        with st.spinner("🤔 TechMate is thinking..."):
            reply = run_async(agent.handle_message(
                user_input,
                session_id=st.session_state.current_session or "temp",
                device=device,
                os_name=os_name
))

            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})

    # -------- Smart Session Naming --------
    if not st.session_state.current_session:
        # Extract clean session title from first user message
        issue_title = user_input.strip().capitalize()
        # Optional: shorten long titles
        if len(issue_title) > 50:
            issue_title = issue_title[:47] + "..."

        new_id = f"session_{len(st.session_state.sessions) + 1}"
        st.session_state.current_session = new_id

        st.session_state.sessions[new_id] = {
            "title": issue_title,
            "messages": st.session_state.messages.copy()
        }

    else:
        # Update existing session messages
        st.session_state.sessions[st.session_state.current_session]["messages"] = st.session_state.messages.copy()

    # Save to file for persistence
    with open(SAVE_FILE, "w") as f:
        json.dump(st.session_state.sessions, f, indent=2)

    st.rerun()
