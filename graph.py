from typing import TypedDict, Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph import END, StateGraph, MessagesState, add_messages

from chains import reflect_chain, verify_chain, rewrite_chain
from react import tool_node


class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]
    verdict: str

# Dopo REFLECT
def after_reflect(state) -> str:
    if len(state["messages"]) > 10:
        return END
    return VERIFY if state["verdict"] == "needs_verification" else END

# Dopo VERIFY
def after_verify(state) -> str:
    if len(state["messages"]) > 20:
        return END
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return TOOLS
    verdict = state["verdict"]
    if verdict == "needs_rewrite":
        return REWRITE
    elif verdict == "needs_verification":
        return VERIFY
    return END

# Dopo REWRITE
def after_rewrite(state) -> str:
    if state.get("iterations", 0) >= 2:
        return END
    verdict = state["verdict"]
    if verdict == "needs_verification":
        return VERIFY
    return END

REFLECT = "reflect"
VERIFY = "verify"
REWRITE = "rewrite"
TOOLS = "tools"

def reflection_node(state: MessageGraph):
    result = reflect_chain.invoke({"messages": state["messages"]})
    verdict = "done"
    for line in result.content.splitlines():
        if("VERDICT" in line):
            verdict = line.replace("VERDICT:","").strip()
            break;
    return {"messages": [result], "verdict": verdict}

def verify_node(state: MessageGraph):
    result = verify_chain.invoke({"messages": state["messages"]})
    verdict = "done"
    for line in result.content.splitlines():
        if ("VERDICT" in line):
            verdict = line.replace("VERDICT:", "").strip()
            break;
    return {"messages": [result], "verdict": verdict}

def rewrite_node(state: MessageGraph):
    result = rewrite_chain.invoke({"messages": state["messages"]})
    verdict = "done"
    for line in result.content.splitlines():
        if ("VERDICT" in line):
            verdict = line.replace("VERDICT:", "").strip()
            break;
    return {"messages": [result], "verdict": verdict}

builder = StateGraph(state_schema=MessageGraph)
builder.add_node(REFLECT,reflection_node)
builder.add_node(VERIFY,verify_node)
builder.add_node(REWRITE,rewrite_node)
builder.add_node(TOOLS, tool_node)
builder.add_conditional_edges(REFLECT,  after_reflect,  {VERIFY: VERIFY, END: END})
builder.add_conditional_edges(REWRITE,  after_rewrite,  {VERIFY: VERIFY, END: END})
builder.add_conditional_edges(VERIFY, after_verify, {
    TOOLS: TOOLS,
    REWRITE: REWRITE,
    VERIFY: VERIFY,
    END: END
})
builder.add_edge(TOOLS, VERIFY)
builder.set_entry_point(REFLECT)

graph = builder.compile()
