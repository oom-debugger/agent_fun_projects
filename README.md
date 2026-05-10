# 🤖 Agentic AI Fun Projects

A collection of hands-on agentic AI projects for practicing the **four core design patterns** from Andrew Ng's Agentic AI curriculum:

| Pattern | Description |
|---|---|
| **Reflection** | Agent reviews, critiques, and iterates on its own output |
| **Tool Use** | Agent calls external APIs, executes code, reads/writes files |
| **Planning** | Agent decomposes a complex goal into a sequence of sub-tasks |
| **Multi-Agent Collaboration** | Multiple specialized agents work together on a shared objective |

---

## Projects

### 1. [Deep Research Agent](docs/01_deep_research_agent.md)
A multi-agent system that takes a research question and autonomously plans, researches, writes, reviews, and revises a polished report with citations.

### 2. [Code Review Agent](docs/02_code_review_agent.md)
A multi-agent system that takes a GitHub PR URL and produces a structured code review using specialist reviewers (security, logic, style).

### 3. [Colab LLM Server + MCP Setup](docs/03_colab_llm_mcp_setup.md)
Infrastructure guide: host an open-source LLM on Google Colab, expose it via ngrok, and connect it to Google Antigravity as an MCP tool.

---

## Quick Start

1. Pick a project (1 or 2)
2. Follow the [Colab LLM setup guide](docs/03_colab_llm_mcp_setup.md) to get your LLM backend running
3. Build the agents step by step using the project doc

## Tech Stack

- **Language:** Python (pure, no agent framework needed)
- **LLM Backend:** Groq (free) / Google AI Studio (free) / Self-hosted on Colab via vLLM
- **Tools:** Tavily search, URL scraping, Wikipedia, GitHub API
- **Protocol:** MCP (Model Context Protocol) for tool integration
