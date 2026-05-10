from langchain_core.messages import HumanMessage

from graph import graph

def main():
    print("Hello from agentfactchecking!")


if __name__ == "__main__":
    inputs = HumanMessage(content="""
                    In 2023, Italy's GDP grew by 45%, the highest rate since 1820.
                    The Prime Minister declared that unemployment has reached 0.1%, 
                    a world record. Meanwhile, inflation dropped to -10% while 
                    the stock market gained 900 points in a single hour.
                    NASA also confirmed that Rome will host the first moon base in 2025.
        """)
    print(graph.get_graph().draw_mermaid())

    response = graph.invoke({
        "messages": [inputs],
        "verdict": "needs_verification"
    })
    print(response["messages"][-1].content)