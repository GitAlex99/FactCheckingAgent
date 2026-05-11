🚀 **I built an AI fact-checking system using LangGraph + Tavily**

Over the past few days, I’ve been experimenting with a multi-agent AI architecture designed to automatically analyze, verify, and correct news articles.

💡 The core idea is simple but powerful:
take an article → extract factual claims → verify them online → rewrite the content if needed.

🧠 **Architecture (LangGraph):**
• REFLECT → extracts all verifiable factual claims  
• VERIFY → checks each claim using real-time web search (Tavily)  
• REWRITE → fixes false or misleading information while preserving structure  
• VERIFY (final pass) → validates the corrected article  

🔁 A controlled loop ensures consistency between verification and rewriting stages.

🛠️ **Tech stack:**
• LangGraph (agent orchestration)  
• LangChain (prompting & chaining)  
• OpenAI GPT-4o-mini (reasoning & rewriting)  
• Tavily (real-time web search)  

📌 **Outcome:**
A fully automated pipeline that simulates a lightweight “news verification system”, useful for exploring agent workflows, retrieval-augmented reasoning, and structured LLM pipelines.

🔥 **Next steps:**
- Improve source reliability scoring  
- Add ranking of evidence quality  
- Introduce explainability for each verdict  

What’s interesting is how much model behavior changes when you force it into a graph-based workflow instead of a single-shot prompt.
