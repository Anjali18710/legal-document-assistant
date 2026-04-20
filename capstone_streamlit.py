import streamlit as st
import os
from typing import TypedDict, List
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from sentence_transformers import SentenceTransformer
import chromadb
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from datetime import datetime

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Legal Document Assistant",
    page_icon="⚖️",
    layout="wide"
)

# ============================================================
# STATE
# ============================================================
class CapstoneState(TypedDict):
    question: str
    messages: List[dict]
    route: str
    retrieved: str
    sources: List[str]
    tool_result: str
    answer: str
    faithfulness: float
    eval_retries: int

FAITHFULNESS_THRESHOLD = 0.7
MAX_EVAL_RETRIES = 2

# ============================================================
# LOAD ALL RESOURCES ONCE
# ============================================================
@st.cache_resource
def load_resources():
    os.environ["GROQ_API_KEY"] = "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"  # ← YOUR KEY

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)
    embedder = SentenceTransformer('all-MiniLM-L6-v2')

    docs = [
        {"id": "doc_001", "topic": "Non-Disclosure Agreement (NDA) Basics", "text": "A Non-Disclosure Agreement (NDA) is a legally binding contract between two or more parties that establishes a confidential relationship. The party or parties who sign the agreement commit to keeping specific information secret and not sharing it with outsiders. NDAs are commonly used in business settings when a company shares proprietary information with employees, contractors, or potential partners. There are two main types: unilateral NDAs, where only one party discloses information, and mutual NDAs, where both parties share confidential information. Key clauses in an NDA include the definition of confidential information, obligations of the receiving party, exclusions from confidentiality, the duration of the agreement, and remedies for breach. Violations of an NDA can result in legal action, including injunctions and monetary damages."},
        {"id": "doc_002", "topic": "Employment Contract Essentials", "text": "An employment contract is a formal agreement between an employer and an employee that outlines the terms and conditions of the working relationship. Essential elements include job title and description, compensation and benefits, working hours, leave entitlements, probation period, notice period for termination, confidentiality obligations, and intellectual property ownership. Employment contracts protect both parties. Fixed-term contracts specify an end date, whereas permanent contracts continue indefinitely until terminated. In India, employment contracts are governed by labour laws such as the Industrial Disputes Act and the Shops and Establishments Act depending on the state."},
        {"id": "doc_003", "topic": "Contract Breach and Remedies", "text": "A breach of contract occurs when one party fails to fulfill their obligations under a legally binding agreement without a lawful excuse. Breaches can be material or minor. Remedies available for breach of contract include: compensatory damages, consequential damages, specific performance, injunctions, and rescission. The injured party has a duty to mitigate their losses. Under the Indian Contract Act 1872, Section 73 deals with compensation for breach, and Section 74 deals with liquidated damages clauses."},
        {"id": "doc_004", "topic": "Intellectual Property Rights Overview", "text": "Intellectual Property (IP) refers to creations of the mind — inventions, literary and artistic works, designs, symbols, names, and images used in commerce. The main types of IP protection are: Patents (protect inventions, typically 20 years), Copyrights (protect original works, lasting author's life plus 60 years in India), Trademarks (protect brand names and logos), and Trade Secrets. In India, IP is governed by the Patents Act 1970, Copyright Act 1957, Trade Marks Act 1999, and the Designs Act 2000."},
        {"id": "doc_005", "topic": "Power of Attorney", "text": "A Power of Attorney (POA) is a legal document that authorizes one person (the agent) to act on behalf of another person (the principal) in legal, financial, or medical matters. A General POA grants broad powers. A Special POA restricts authority to specific transactions. A Durable POA remains effective even if the principal becomes mentally incapacitated. A Medical POA covers healthcare decisions. In India, POAs are governed by the Powers of Attorney Act 1882."},
        {"id": "doc_006", "topic": "Lease Agreement Key Terms", "text": "A lease agreement is a contract between a landlord and a tenant for the rental of property. Key terms include: lease duration, rent amount and due date, security deposit, maintenance responsibilities, pet policy, subletting rights, termination clauses, and default and eviction procedures. In India, residential leases above 11 months must be registered with the Sub-Registrar's office under the Registration Act 1908."},
        {"id": "doc_007", "topic": "Consumer Protection Laws", "text": "The Consumer Protection Act 2019 protects consumers against unfair trade practices and product defects. The Act establishes three-tier quasi-judicial bodies: District Consumer Disputes Redressal Commission (claims up to Rs 1 crore), State Commission (Rs 1 crore to Rs 10 crores), and National Commission (above Rs 10 crores). Consumers can file complaints for defective goods, deficient services, unfair trade practices, and misleading advertisements. Complaints must be filed within 2 years from the date of cause of action."},
        {"id": "doc_008", "topic": "Arbitration and Dispute Resolution", "text": "Arbitration is an alternative dispute resolution method where disputing parties submit their conflict to one or more arbitrators whose decision is binding. It is faster and more private than court litigation. In India, arbitration is governed by the Arbitration and Conciliation Act 1996. The arbitral award is final and enforceable like a court decree. Mediation and conciliation are other ADR methods where a neutral third party helps parties reach a voluntary settlement."},
        {"id": "doc_009", "topic": "Legal Due Diligence in Contracts", "text": "Legal due diligence is the process of thoroughly investigating a contract or transaction before signing. A lawyer reviews: identity and legal capacity of all parties, existence of prior liabilities, indemnification clauses, force majeure clauses, governing law and jurisdiction clauses, exit clauses, and any pending litigation. Due diligence is critical in mergers and acquisitions, property purchases, and investment deals."},
        {"id": "doc_010", "topic": "Criminal vs Civil Law Differences", "text": "Criminal law deals with offences against the state such as theft, assault, and murder. The standard of proof is beyond reasonable doubt. Civil law deals with disputes between private parties. The standard of proof is balance of probabilities. Remedies are compensatory — typically damages, injunctions, or specific performance. In India, criminal law is governed by the Bharatiya Nyaya Sanhita 2023, and civil disputes follow the Code of Civil Procedure 1908."}
    ]

    client = chromadb.Client()
    collection = client.create_collection("legal_kb")
    texts = [d["text"] for d in docs]
    ids = [d["id"] for d in docs]
    metadatas = [{"topic": d["topic"]} for d in docs]
    embeddings = embedder.encode(texts).tolist()
    collection.add(documents=texts, embeddings=embeddings, ids=ids, metadatas=metadatas)

    def memory_node(state):
        messages = state.get("messages", [])
        messages.append({"role": "user", "content": state["question"]})
        return {"messages": messages[-6:]}

    def router_node(state):
        prompt = f"""You are a router for a Legal Document Assistant.
Reply with ONLY ONE WORD: retrieve, tool, or memory_only
- retrieve: legal topics, contracts, laws, agreements, rights
- tool: today's date or current time  
- memory_only: greetings or small talk
Question: {state['question']}"""
        response = llm.invoke([HumanMessage(content=prompt)])
        route = response.content.strip().lower()
        if route not in ["retrieve", "tool", "memory_only"]:
            route = "retrieve"
        return {"route": route}

    def retrieval_node(state):
        q_emb = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        context = ""
        sources = []
        for chunk, meta in zip(results["documents"][0], results["metadatas"][0]):
            context += f"\n[{meta['topic']}]\n{chunk}\n"
            sources.append(meta["topic"])
        return {"retrieved": context, "sources": sources}

    def skip_retrieval_node(state):
        return {"retrieved": "", "sources": []}

    def tool_node(state):
        try:
            now = datetime.now()
            result = f"Current date and time: {now.strftime('%A, %B %d, %Y at %I:%M %p')}"
        except Exception as e:
            result = f"Error: {str(e)}"
        return {"tool_result": result}

    def answer_node(state):
        retrieved = state.get("retrieved", "")
        tool_result = state.get("tool_result", "")
        eval_retries = state.get("eval_retries", 0)
        system_prompt = """You are a Legal Document Assistant.
STRICT RULE: Answer ONLY from the provided context.
If the answer is not in the context, say: 'I don't have information about that in my knowledge base. Please consult a qualified lawyer.'
Never fabricate legal information."""
        if eval_retries > 0:
            system_prompt += "\nBe more specific and stick strictly to the context."
        user_prompt = f"""Context:
{retrieved if retrieved else 'No context available.'}
{f'Tool Result: {tool_result}' if tool_result else ''}
Question: {state['question']}
Answer strictly from the context:"""
        response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        return {"answer": response.content.strip()}

    def eval_node(state):
        retrieved = state.get("retrieved", "")
        eval_retries = state.get("eval_retries", 0)
        if not retrieved:
            return {"faithfulness": 1.0, "eval_retries": eval_retries}
        prompt = f"""Rate faithfulness 0.0-1.0. Reply with ONLY a number.
Context: {retrieved[:400]}
Answer: {state.get('answer','')[:300]}
Score:"""
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            score = float(response.content.strip())
            score = max(0.0, min(1.0, score))
        except:
            score = 0.8
        return {"faithfulness": score, "eval_retries": eval_retries + 1}

    def save_node(state):
        messages = state.get("messages", [])
        messages.append({"role": "assistant", "content": state.get("answer", "")})
        return {"messages": messages}

    def route_decision(state):
        r = state.get("route", "retrieve")
        return "tool" if r == "tool" else "skip" if r == "memory_only" else "retrieve"

    def eval_decision(state):
        if state.get("faithfulness", 1.0) < FAITHFULNESS_THRESHOLD and state.get("eval_retries", 0) < MAX_EVAL_RETRIES:
            return "answer"
        return "save"

    graph = StateGraph(CapstoneState)
    graph.add_node("memory", memory_node)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip", skip_retrieval_node)
    graph.add_node("tool", tool_node)
    graph.add_node("answer", answer_node)
    graph.add_node("eval", eval_node)
    graph.add_node("save", save_node)
    graph.set_entry_point("memory")
    graph.add_edge("memory", "router")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip", "answer")
    graph.add_edge("tool", "answer")
    graph.add_edge("answer", "eval")
    graph.add_edge("save", END)
    graph.add_conditional_edges("router", route_decision, {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
    graph.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})
    app = graph.compile(checkpointer=MemorySaver())

    return app

# ============================================================
# MAIN UI
# ============================================================
st.title("⚖️ Legal Document Assistant")
st.caption("Ask me anything about legal documents, contracts, and Indian law.")

# Sidebar
with st.sidebar:
    st.header("📚 Knowledge Base Topics")
    topics = [
        "📄 NDA & Confidentiality",
        "💼 Employment Contracts",
        "⚠️ Contract Breach & Remedies",
        "💡 Intellectual Property",
        "📜 Power of Attorney",
        "🏠 Lease Agreements",
        "🛡️ Consumer Protection",
        "⚖️ Arbitration & ADR",
        "🔍 Legal Due Diligence",
        "🏛️ Criminal vs Civil Law"
    ]
    for t in topics:
        st.write(t)
    st.divider()
    if st.button("🔄 New Conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = f"thread_{datetime.now().timestamp()}"
        st.rerun()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "thread_001"

# Load app
app = load_resources()

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
if prompt := st.chat_input("Ask a legal question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = app.invoke(
                {"question": prompt, "messages": [], "tool_result": "", "eval_retries": 0},
                {"configurable": {"thread_id": st.session_state.thread_id}}
            )
            answer = result["answer"]
            sources = result.get("sources", [])

        st.write(answer)
        if sources:
            st.caption(f"📚 Sources: {', '.join(sources)}")

    st.session_state.messages.append({"role": "assistant", "content": answer})