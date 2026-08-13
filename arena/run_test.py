# pyrefly: ignore [missing-import]
from langchain_core.messages import HumanMessage
from graph import build_graph

app = build_graph()

initial_state = {
    "messages": [HumanMessage(content="Should AI development be regulated?")],
    "topic": "Should AI development be regulated?",
    "current_speaker": "elena",
    "last_speaker": None,
    "turn_count": 0,
    "max_turns": 4,
    "tool_context": None,
    "pending_interrupt": None,
    "human_target": None,
    "exit_requested": False,
    "tool_log": [],
    "scores": {},
    "last_turn_score": None,
    "finished": False,
    "web_context": {},
}

seen_count = 0
final_state = None

for state in app.stream(initial_state, stream_mode="values"):
    final_state = state
    messages = state["messages"]
    new_messages = messages[seen_count:]
    seen_count = len(messages)

    for msg in new_messages:
        speaker = getattr(msg, "name", None) or msg.type
        if speaker == "Moderator Summary":
            print("\n" + "*" * 60)
            print(msg.content)
            print("*" * 60)
        else:
            print(f"\n{'='*50}")
            print(f"{speaker}: {msg.content}")
            print(f"{'='*50}")

print("\n" + "-" * 50)
print("Final turn_count:", final_state["turn_count"])
print("Final scores:", final_state.get("scores"))
print("-" * 50)