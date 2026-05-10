from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
load_dotenv()

tools = [TavilySearch(max_results=10)]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

