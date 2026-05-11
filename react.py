from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode

load_dotenv()

tools = [TavilySearch(max_results=10)]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)

tool_node = ToolNode(tools)

