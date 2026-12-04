# DOAA Academic Assistant: RAG from Scratch + Agentic AI

An AI assistant that answers questions about the **IIT Kanpur Dean of Academic Affairs (DOAA)** website: academic rules, thesis procedures, branch change, SPI/CPI, exam schedules and notices. It is built three ways on the same knowledge base:

1. a **RAG pipeline written from scratch** (scraper → chunking → embeddings → FAISS → grounded generation),
2. a **LangGraph agent** with tools, a self-checking reflection loop, memory, and an **MCP server**,
3. a **CrewAI** multi-agent crew.

The answers are then evaluated with **LLM-as-a-judge** and compared against my own human scores. Everything runs **locally** on **Qwen2.5-0.5B-Instruct**, with no paid API.

## Architecture

```
DOAA website (76 pages + linked PDFs)
        │  scrape, remove repeated menu/footer lines
        ▼
1.59M characters ──► 1,989 chunks (1,000 chars, 200 overlap) ──► BGE-small embeddings (384-d) ──► FAISS
                                                                                                   │
              ┌────────────────────────────────────────────────────────────────────────────────────┤
              ▼                                   ▼                                                ▼
     RAG: top-3 chunks → Qwen           LangGraph agent                                     CrewAI crew
                                 reasoner → tool → answer → quality check          research agent → calculator → QA reviewer
                                      ▲                        │ retry (≤3)
                                      └────────────────────────┘
                                 tools: DOAA search · SPI calculator · thesis lookup · schedule lookup
                                 + MemorySaver + MCP server (FastMCP) + ReAct baseline
```

## Results and findings

**RAG: cleaning and chunking decide answer quality**

| Version | Chunks | "What is the State of Art seminar deadline?" |
|---|---|---|
| v1: 2,048-char chunks, no overlap, raw text | 996 | retrieved a navigation-menu chunk → model **invented "fourteen days"** ❌ |
| v2: boilerplate removed, 1,000-char chunks + 200 overlap, BGE query instruction, top-3 | 1,989 | retrieved the PG-manual section → **"6 months after the comprehensive exam"** ✅ |

**LangGraph agent vs prebuilt ReAct (same 0.5B model)**
- **Tool choice:** the hand-built graph chose the **correct tool for every test question**. `create_react_agent` made **no tool calls at all** and got the SPI arithmetic wrong.
- **Reflection:** the quality checker caught an answer that dropped the calculator's result (SPI = 139/17 = **8.18**) and triggered a successful retry.
- **Memory:** `MemorySaver` recalled the user's name and department exactly in a second turn.
- **Honest failure:** for a mid-semester exam question, the scraper had never reached the real schedule. The model answered confidently with an end-semester date, and the rule-based checker could not detect the error.

**CrewAI with a 0.5B model.** The crew runs end to end, but delegation and CrewAI's LLM-based memory need a stronger model. Some answers drifted off-topic, and memory recalled a wrong name because the model could not produce valid JSON. The hand-built LangGraph flow was much more reliable at this model size.

**LLM-as-a-judge vs my own scores** (5 questions × relevance / faithfulness / completeness)

| Exact agreement | Within ±1 point |
|:-:|:-:|
| 6 / 15 (40%) | 15 / 15 (100%) |

The ±1 agreement looks high, but the judge gave a 3 in 10 of its 15 scores (**central-tendency bias**) and barely separated good answers from weak ones. A 0.5B model is not a reliable judge. The notebook discusses fixes: a stronger judge, a rubric with examples, and fact-by-fact checks.

## Repository

```
├── doaa_rag_agent.ipynb   # the full project: RAG → LangGraph + MCP → CrewAI → evaluation → design notes
├── doaa_mcp_server.py     # FastMCP server exposing search_doaa, calculate_spi, check_branch_change
├── requirements.txt
└── .gitignore
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook doaa_rag_agent.ipynb
```

- **Corpus:** the notebook scrapes the public DOAA website and saves the cleaned text to `doaa_corpus.txt`. The file isn't committed, so run the scraping cell once and the rest of the notebook (and the MCP server) reuse it.
- **MCP server on its own:** `python doaa_mcp_server.py` serves the tools over stdio to any MCP host, such as Claude Desktop or a LangGraph agent via `langchain-mcp-adapters`.
- **Hardware:** a CUDA GPU is recommended, but the 0.5B model also runs on CPU.

## Tech stack

PyTorch · Hugging Face Transformers · sentence-transformers (BAAI/bge-small-en-v1.5) · FAISS · BeautifulSoup · pypdf · LangChain · LangGraph · FastMCP / MCP · langchain-mcp-adapters · CrewAI · Flask (local OpenAI-compatible endpoint) · Qwen2.5-0.5B-Instruct

## References
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020)
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2023)
- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023)
- Model Context Protocol: https://modelcontextprotocol.io · LangGraph: https://langchain-ai.github.io/langgraph/ · CrewAI: https://docs.crewai.com/
