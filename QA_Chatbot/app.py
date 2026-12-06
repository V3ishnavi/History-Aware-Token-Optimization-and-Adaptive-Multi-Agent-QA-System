import streamlit as st
from src.Chatbot import Chatbot

st.set_page_config(
    page_title="AI Chatbot",
    page_icon="💬",
    layout="centered"
)

# ---------------- PAGE STYLING ----------------

st.markdown("""
<style>
    .block-container {
        max-width: 850px;
        padding-top: 2rem;
    }

    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        text-align: center;
        color: #888888;
        margin-bottom: 2rem;
    }

    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 12px;
    }

    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .badge-low { background-color: #2e7d3220; color: #4caf50; border: 1px solid #4caf50; }
    .badge-medium { background-color: #f57c0020; color: #ff9800; border: 1px solid #ff9800; }
    .badge-high { background-color: #d32f2f20; color: #f44336; border: 1px solid #f44336; }
    .badge-retrieved { background-color: #0288d120; color: #0288d1; border: 1px solid #0288d1; }
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">AI Chatbot</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Dynamic History-Conditioned Marginal Token Allocation</div>',
    unsafe_allow_html=True
)

# ---------------- INITIALIZE CHATBOT ----------------

@st.cache_resource
def load_chatbot():
    return Chatbot()

try:
    bot = load_chatbot()
except Exception as e:
    st.error(f"Could not initialize chatbot: {e}")
    st.stop()

# ---------------- CHAT HISTORY & TOKEN BUDGET ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Apply pending budget updates BEFORE the slider widget is instantiated
if "token_budget_to_apply" in st.session_state:
    st.session_state.token_budget = st.session_state.token_budget_to_apply
    del st.session_state.token_budget_to_apply

if "token_budget" not in st.session_state:
    st.session_state.token_budget = 5000

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("Settings")
    st.write("Dynamic Token Allocation Configuration")

    token_budget = st.slider(
        "Available Token Budget (B)",
        min_value=0,
        max_value=5000,
        step=25,
        key="token_budget",
        help="Initial pool of 5,000 tokens. Tokens consumed by prompts and generation are automatically subtracted from this budget."
    )

    if st.button("Reset budget to 5,000", use_container_width=True):
        st.session_state.token_budget_to_apply = 5000
        st.rerun()

    if st.button("Clear displayed chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.token_budget_to_apply = 5000
        st.rerun()

    with st.expander("🤖 Agent Activation (MVOI)"):
        st.caption("Which agents fired last turn and their MVOI scores")
        last_meta = getattr(bot, "last_metadata", {})
        agent_routing = last_meta.get("agent_routing", {})
        if agent_routing:
            routing = agent_routing.get("routing", {})
            scores  = agent_routing.get("scores",  {})
            forced  = agent_routing.get("forced",  [])
            exec_log = agent_routing.get("execution_log", [])

            agent_labels = {
                "memory":    "🧠 Memory Agent",
                "retriever": "🔍 Retriever Agent",
                "reasoning": "⚙️ Reasoning Agent",
                "verifier":  "✅ Verifier Agent",
            }
            for agent, label in agent_labels.items():
                activated = routing.get(agent, False)
                score     = scores.get(agent, 0.0)
                tag = ""
                if agent in forced:
                    tag = " ⚡ force"
                if activated:
                    # find actual_delta from exec_log
                    delta_str = ""
                    for entry in exec_log:
                        if entry.get("agent") == agent:
                            delta_str = f" | Δ={entry.get('actual_delta', 0):.3f} | {entry.get('tokens_used', 0)}t"
                    st.markdown(f"✅ **{label}** &nbsp; `MVOI {score:.3f}`{tag}{delta_str}")
                else:
                    st.markdown(f"⬜ ~~{label}~~ &nbsp; `MVOI {score:.3f}` skipped")
        else:
            st.caption("No turn processed yet.")

    with st.expander("🗄️ Stored Temporal Memories"):
        try:
            stored_memories = bot.database.get_all_temporal_memories(conversation_id=1)
            if stored_memories:
                for sm in stored_memories:
                    status_icon = "🟢" if sm['status'] == 'current' else ("🟡" if sm['status'] == 'superseded' else "🔴")
                    st.markdown(f"{status_icon} **{sm['entity']}** (`v{sm['version']}` - *{sm['status']}*)")
                    v_to = sm.get('valid_to', 'Present') or 'Present'
                    v_from = (sm.get('valid_from') or '')[:10]
                    st.caption(f"Value: `{sm['value']}` | Valid: {v_from} to {v_to}")
                    if sm.get('conflict_note'):
                        st.caption(f"⚠️ {sm['conflict_note']}")
            else:
                st.caption("No temporal memories recorded yet.")
        except Exception as e:
            st.caption(f"Could not load memories: {e}")

    st.divider()
    st.caption("Powered by Groq, HuggingFace & PostgreSQL")

# ---------------- HELPER: DISPLAY TOKEN METRICS ----------------

def render_token_breakdown(meta: dict):
    if not meta:
        return

    analysis = meta.get("analysis", {})
    complexity = analysis.get("complexity_label", "MEDIUM")
    allocations = meta.get("allocations", {})
    utilities = meta.get("marginal_utilities", {})
    usage = meta.get("actual_usage", {})
    overhead = meta.get("fixed_overhead", 0)

    badge_class = f"badge-{complexity.lower()}"
    if complexity == "RETRIEVED":
        badge_html = f'<span class="badge {badge_class}">Retrieved (Memory Cache)</span>'
    else:
        badge_html = f'<span class="badge {badge_class}">{complexity} Complexity</span>'

    with st.expander("📊 Marginal Token Allocation Breakdown"):
        st.markdown(
            f"**Query Complexity:** {badge_html} &nbsp;|&nbsp; "
            f"**Historical Dependency:** `{analysis.get('historical_dependency', 0)}` &nbsp;|&nbsp; "
            f"**Prompt Overhead:** `{overhead} tokens`",
            unsafe_allow_html=True
        )

        rows = []
        op_labels = {
            "historical_retrieval": "Historical Retrieval",
            "document_retrieval": "Document / Evidence",
            "reasoning": "Multi-Step Reasoning",
            "verification": "Verification",
            "final_answer": "Final Generation"
        }

        for op, label in op_labels.items():
            u_score = utilities.get(op, 0.0)
            alloc = allocations.get(op, 0)
            used = usage.get(op)
            if used is None:
                used = usage.get(f"{op}_allocated", alloc)
            rows.append({
                "Operation": label,
                "Marginal Utility (per 100t)": f"{u_score:.2f}",
                "Allocated Tokens": alloc,
                "Actual Tokens": used
            })

        st.table(rows)

        col1, col2, col3 = st.columns(3)
        col1.metric("Available Budget", meta.get("token_budget", 2000))
        col2.metric("Prompt Overhead", overhead)
        col3.metric("Total Tokens Used", usage.get("total_used", "-"))



# ---------------- DISPLAY MESSAGES ----------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "metadata" in message:
            render_token_breakdown(message["metadata"])

# ---------------- CHAT INPUT ----------------

if prompt := st.chat_input("Type your message here..."):

    if st.session_state.token_budget < 100:
        st.warning("⚠️ Insufficient token budget remaining! Please reset or adjust the budget in the sidebar.")
    else:
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing complexity & optimizing tokens..."):
                try:
                    current_budget = st.session_state.token_budget
                    response, meta = bot.chat(prompt, token_budget=current_budget, return_meta=True)
                    st.markdown(response)
                    render_token_breakdown(meta)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response,
                        "metadata": meta
                    })

                    # Subtract consumed tokens from the budget
                    used_tokens = meta.get("actual_usage", {}).get("total_used", 0)
                    new_budget = max(0, current_budget - used_tokens)
                    st.session_state.token_budget_to_apply = new_budget
                    st.rerun()

                except Exception as e:
                    st.error(f"Something went wrong: {e}")
