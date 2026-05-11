from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import MessagesState
from react import llm, llm_with_tools

load_dotenv()


system_reflection_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         """
         You are the ANALYZE node of a news fact-checking system.
         Your task is to:
         1. Read the article
         2. Extract the main factual claims
         3. Determine whether each claim requires verification
 
         A verifiable claim is:
         - objective
         - specific
         - based on facts that can be checked externally
 
         Do NOT extract:
         - opinions
         - emotional statements
         - rhetorical questions
         - generic commentary  
 
         For each claim:
         - keep it concise
         - preserve important details (dates, names, numbers, locations)
 
         IMPORTANT RULE:
         If the article contains ANY of the following, you MUST use needs_verification:
         - specific dates or years
         - names of people, places, or organizations
         - numbers, statistics, or measurements
         - events that can be fact-checked externally
 
         You MUST write EXACTLY one of the following lines:
         VERDICT: needs_verification
         VERDICT: done
 
         Use needs_verification if ANY verifiable claim is present, regardless of how plausible it seems.
         Use done ONLY if the article contains NO verifiable factual claims whatsoever.   
        """),
        MessagesPlaceholder(variable_name="messages")
    ]
)

system_verification_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         """
         You are the VERIFY node of a news fact-checking system.
         You have access to a web search tool. You MUST use it to verify claims.
 
         Your workflow:
         1. Read the claims extracted from the article
         2. For each claim, search the web using the search tool
         3. Analyze the search results
         4. Give a final verdict based on what you found
 
         Search guidelines:
         - Always search before giving a verdict
         - Use specific queries: include names, dates, numbers, locations
         - Run multiple searches if needed (one per claim)
         - Only trust what the search results confirm
 
         After searching, evaluate each claim:
         - TRUE: confirmed by reliable sources in the search results
         - FALSE: contradicted by search results
         - MISLEADING: partially true but missing context
         - UNCERTAIN: search results are insufficient or conflicting
 
         You MUST write EXACTLY one of the following lines at the end:
         VERDICT: needs_verification  ← if search results are insufficient or conflicting
         VERDICT: needs_rewrite       ← if claims are clearly false or misleading
         VERDICT: done                ← ONLY if ALL claims are confirmed true by search results
         """),
        MessagesPlaceholder(variable_name="messages")
    ]
)

system_rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
        """
        You are the REWRITE node of a news fact-checking system.
        
        Your job:
        - Rewrite the article replacing all false or misleading claims 
          with the correct facts found by VERIFY
        - Keep the same structure and style
        - Only change what is factually wrong
        
        After rewriting, write EXACTLY:
        VERDICT: needs_verification  ← so VERIFY can check the rewritten article
        VERDICT: done                ← ONLY if no rewriting was needed
        """),
        MessagesPlaceholder(variable_name="messages")
    ]
)

reflect_chain = system_reflection_prompt | llm
verify_chain = system_verification_prompt | llm_with_tools
rewrite_chain = system_rewrite_prompt | llm
