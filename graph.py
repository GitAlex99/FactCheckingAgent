from typing import TypedDict, Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph import END, StateGraph, MessagesState, add_messages

from chains import reflect_chain, verify_chain, rewrite_chain


class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]
    verdict: str

def should_continue(state: MessageGraph) -> str:
    if len(state["messages"]) > 6:
        return END

    verdict = state["verdict"]
    if verdict == "needs_verification":
        return VERIFY
    elif verdict == "needs_rewrite":
        return REWRITE
    else:
        return END

REFLECT = "reflect"
VERIFY = "verify"
REWRITE = "rewrite"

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
builder.add_edge(VERIFY,REFLECT)
builder.add_edge(REWRITE,REFLECT)

builder.add_conditional_edges(REFLECT,should_continue, path_map={
        VERIFY: VERIFY,
        REWRITE: REWRITE,
        END: END
    })

builder.set_entry_point(REFLECT)

graph = builder.compile()
