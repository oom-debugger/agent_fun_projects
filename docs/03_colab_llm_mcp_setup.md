# Colab LLM Server + MCP Setup Guide

How to host an open-source LLM on Google Colab, expose it as an API, and connect it to your agent (or Google Antigravity) via MCP.

This guide is **shared infrastructure** — it works with any project in this repo ([Deep Research Agent](01_deep_research_agent.md), [Code Review Agent](02_code_review_agent.md), or your own).

---

## Overview

```mermaid
graph LR
    A["1️⃣ Colab<br/>Launch notebook<br/>+ GPU runtime"] --> B["2️⃣ vLLM<br/>Start model server<br/>on port 8000"]
    B --> C["3️⃣ ngrok<br/>Create public tunnel<br/>→ get URL"]
    C --> D["4️⃣ MCP Bridge<br/>Start local server<br/>pointing to ngrok URL"]
    D --> E["5️⃣ Antigravity<br/>Restart with<br/>updated config"]
    
    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style B fill:#1a1a2e,stroke:#0f3460,color:#fff
    style C fill:#1a1a2e,stroke:#533483,color:#fff
    style D fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#0f3460,color:#fff
```

---

## LLM Backend Options (All Free)

You have **3 tiers** — pick based on how impressive you want the infrastructure to be.

### Option A: Free Cloud APIs (Easiest — recommended to start)

No GPU, no hosting, just API keys. All have free tiers:

| Provider | Model | Free Tier | Best For |
|---|---|---|---|
| **Google AI Studio** | Gemini 2.0 Flash | Very generous RPM/RPD | Large context (1M+ tokens), best free value |
| **Groq** | Llama 3.1 70B, Mixtral | Fast inference, rate-limited | Speed-critical agent loops |
| **OpenRouter** | Many models | Some free models | Switching between models easily |

All use **OpenAI-compatible APIs** — same `openai` Python SDK, just change `base_url`:

```python
from openai import OpenAI

# Groq example
client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key="your-groq-key")

# Google AI Studio example
client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key="your-gemini-key")
```

### Option B: Self-Hosted on Colab (Most Impressive ⭐)

Run an open-source model on Google Colab's GPU → expose via ngrok → query with standard OpenAI SDK.

**Why this is great:** You're not just building agents — you're also deploying your own LLM infrastructure. Graders love this. With Colab Pro, you run 70B models for your existing subscription cost — zero API credits.

**Models by Colab tier:**

| Colab Tier | GPU | VRAM | Models You Can Run |
|---|---|---|---|
| **Free** | T4 | 16 GB | Llama 3.1 8B, Phi-3 mini, Qwen 2.5 7B |
| **Pro** ⭐ | A100 | 40 GB | **Llama 3.1 70B** (4-bit), **Mixtral 8x7B**, Qwen 2.5 72B (4-bit), CodeLlama 34B |
| **Pro+** | A100 | 80 GB | Llama 3.1 70B (full), Mixtral 8x22B (4-bit) |

### Option C: Hybrid (Best of Both Worlds)

Use **Groq/Gemini free API** for development (instant, reliable), then switch to **Colab self-hosted** for the final demo. Since all options use the OpenAI SDK, switching is a **one-line `base_url` change**.

```
Phase 1: Build agents using Groq/Gemini free API (instant, reliable)
    ↓
Phase 2: Test & iterate (no GPU worries, no disconnects)
    ↓
Phase 3: Before demo, spin up Colab notebook with vLLM + ngrok
    ↓
Phase 4: Change one line (base_url) → agents now talk to YOUR model
    ↓
Phase 5: Demo 🎤
```

---

## Colab Setup — Step by Step

### Step 1: Launch Colab (in browser)

- Go to [colab.research.google.com](https://colab.research.google.com)
- Open/create your notebook
- Runtime → Change runtime type → **A100 GPU** (Pro) or **T4** (Free)
- Run the setup cell:

```python
# Cell 1: Install
!pip install vllm pyngrok
```

### Step 2: Start the model server

```python
# Cell 2: Launch vLLM (takes 2-5 min to download model on first run)
import subprocess, time

MODEL = "meta-llama/Llama-3.1-70B-Instruct"  # or "meta-llama/Llama-3.1-8B-Instruct" for free tier

process = subprocess.Popen(
    ["python", "-m", "vllm.entrypoints.openai.api_server",
     "--model", MODEL,
     "--port", "8000",
     "--quantization", "awq",          # 4-bit quantization for 70B
     "--max-model-len", "4096"],       # limit context to save VRAM
    stdout=subprocess.PIPE, stderr=subprocess.PIPE
)

# Wait for server to be ready
time.sleep(60)  # vLLM takes ~60s to load a 70B model
!curl -s http://localhost:8000/v1/models | python -m json.tool
```

### Step 3: Expose via ngrok

```python
# Cell 3: Create public tunnel
from pyngrok import ngrok

# Authenticate (get token from ngrok.com dashboard)
!ngrok config add-authtoken YOUR_NGROK_TOKEN

public_url = ngrok.connect(8000, "http")
print(f"╔══════════════════════════════════════════╗")
print(f"║  Your LLM API: {public_url.public_url}/v1  ║")
print(f"╚══════════════════════════════════════════╝")
print(f"\nCopy this URL to your MCP bridge server!")
```

### Step 4: Test the endpoint

```python
# Cell 4: Verify it works
from openai import OpenAI

client = OpenAI(
    base_url=f"{public_url.public_url}/v1",
    api_key="EMPTY"
)

response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Hello! What is 2+2?"}],
)
print(response.choices[0].message.content)
```

---

## Connecting to Your Agent Code (Direct — No MCP)

The simplest way to use your Colab-hosted model from your agent code:

```python
from openai import OpenAI

# Just point to your ngrok URL
client = OpenAI(
    base_url="https://xxxx-xx-xx.ngrok-free.app/v1",
    api_key="EMPTY"
)

# Use exactly like OpenAI
response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-70B-Instruct",
    messages=[
        {"role": "system", "content": "You are a research planner..."},
        {"role": "user", "content": "What are the pros and cons of remote work?"},
    ],
    response_format={"type": "json_object"},
)
```

This works for your own agent code (the Deep Research Agent, Code Review Agent, etc.).

---

## Connecting to Google Antigravity via MCP

If you want **Antigravity itself** to use your Colab-hosted model as a tool, you need an MCP bridge server.

### Why MCP?

```
 Direct (your agent code):
   Your Python agent  →  OpenAI SDK  →  Colab vLLM endpoint
   ✅ Simple, fast — use this for your agent

 MCP (for Antigravity):
   Antigravity  →  MCP Server  →  Colab vLLM endpoint
   ✅ Lets Antigravity use your model as a tool
```

Antigravity uses its **own built-in LLM** for reasoning — you can't swap that. But you *can* give it a **tool** that queries your Colab model. This is a smart cost optimization: run a 70B model on your Colab Pro A100, zero API credits.

### Step 1: Create the MCP Bridge Server

Save this file on your **local machine** (not Colab):

```python
# custom_llm_mcp_server.py
import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent
from openai import OpenAI

# ⚠️ UPDATE THIS with the ngrok URL from your Colab notebook
COLAB_URL = "https://xxxx-xx-xx.ngrok-free.app/v1"
MODEL_NAME = "meta-llama/Llama-3.1-70B-Instruct"

app = Server("colab-llm")
client = OpenAI(base_url=COLAB_URL, api_key="EMPTY")

@app.tool()
async def query_colab_llm(prompt: str, system_prompt: str = "") -> list[TextContent]:
    """Query the Colab-hosted LLM. Use for research, analysis, or text generation."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=2000,
    )
    return [TextContent(type="text", text=response.choices[0].message.content)]

async def main():
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
```

Install the dependency:
```bash
pip install mcp openai
```

### Step 2: Configure Antigravity

Edit `C:\Users\<username>\.gemini\antigravity\mcp_config.json`:

```json
{
  "mcpServers": {
    "time": {
      "command": "uvx",
      "args": ["mcp-server-time", "--local-timezone=America/Los_Angeles"]
    },
    "tavily-search": {
      "command": "npx",
      "args": ["-y", "tavily-mcp@latest"],
      "env": {
        "TAVILY_API_KEY": "your-tavily-api-key"
      }
    },
    "fetch": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-fetch"]
    },
    "wikipedia": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-wikipedia"]
    },
    "colab-llm": {
      "command": "python",
      "args": ["C:/Users/<username>/path/to/custom_llm_mcp_server.py"]
    }
  }
}
```

Then **restart Antigravity**.

### Step 3: Verify

Ask Antigravity: *"Use the colab-llm tool to explain what a ReAct loop is."*

It should route the request through MCP → your bridge server → ngrok → Colab → vLLM → back.

---

## MCP Tool Servers for Your Agent

Besides the LLM bridge, you can also configure MCP servers as **tools** for your agent:

| MCP Server | What it does | Config |
|---|---|---|
| `tavily-mcp` | Web search | `npx -y tavily-mcp@latest` |
| `@modelcontextprotocol/server-fetch` | URL scraping | `npx -y @modelcontextprotocol/server-fetch` |
| `@modelcontextprotocol/server-wikipedia` | Wikipedia lookup | `npx -y @modelcontextprotocol/server-wikipedia` |
| `@modelcontextprotocol/server-brave-search` | Brave search (alt) | `npx -y @modelcontextprotocol/server-brave-search` |

### Parsing MCP Responses in Python

The `call_tool` result is a `CallToolResult` object, not a plain string. Here's how to extract the data:

```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def call_mcp_tool(session, tool_name: str, args: dict) -> str:
    """Call an MCP tool and extract the text response."""
    result = await session.call_tool(tool_name, arguments=args)
    
    # result.content is a list of content blocks
    texts = []
    for block in result.content:
        if block.type == "text":
            texts.append(block.text)        # plain text response
        elif block.type == "image":
            pass                             # binary image data (skip or save)
        elif block.type == "resource":
            texts.append(block.resource.text) # embedded resource
    
    return "\n".join(texts)
```

### When to Use MCP vs Plain Functions

| Scenario | Use MCP? | Use plain Python? |
|---|---|---|
| Solo project, single agent | ❌ | ✅ Simpler |
| Want to share tools across clients (Antigravity, Claude, VS Code) | ✅ | ❌ |
| Team project with different languages | ✅ MCP bridges them | ❌ |
| Tight timeline | ❌ Skip overhead | ✅ |
| Demonstrating emerging standards | ✅ Resume-worthy | ❌ |
| Your course specifically covers MCP | ✅ Required | ❌ |

**Recommendation:** Start with plain Python functions (get agents working), then optionally add MCP as a bonus.

---

## Full Data Flow

```
You (in Antigravity or your agent)
  → "Research the environmental impact of batteries"
    → Agent calls tools: search_web, scrape_url (Python functions or MCP)
    → Agent calls LLM: Colab vLLM via OpenAI SDK (direct) or MCP bridge
      → ngrok tunnels to Colab port 8000
        → vLLM runs inference on A100 GPU
          → Response flows back through the chain
            → Agent processes result, continues pipeline
```

---

## Startup Checklist

Every time you want to use the system:

- [ ] Open Colab → select GPU runtime (A100 for Pro, T4 for Free)
- [ ] Run Cell 1: `pip install vllm pyngrok`
- [ ] Run Cell 2: Start vLLM server (wait ~60s)
- [ ] Run Cell 3: Create ngrok tunnel → **copy the URL**
- [ ] Update `COLAB_URL` in `custom_llm_mcp_server.py` with the new ngrok URL
- [ ] Restart Antigravity (if using MCP bridge)
- [ ] Test one query end-to-end
- [ ] Run your agent / demo

## Shutdown Checklist

- [ ] Stop ngrok tunnel (optional — dies with notebook)
- [ ] Disconnect Colab runtime to free GPU
- [ ] No need to change Antigravity config (MCP server just won't respond until Colab is up again)

---

## Troubleshooting

| Problem | Solution |
|---|---|
| Colab disconnects | Colab free = ~90 min idle limit. Pro = ~24h. Start fresh before demo. |
| OOM (out of memory) | Use `--quantization awq` for 70B, or switch to 8B model |
| ngrok URL changes every restart | You must update `COLAB_URL` in the bridge server and restart it |
| vLLM takes forever to start | First run downloads the model (~15 GB for 8B, ~40 GB for 70B 4-bit). Subsequent runs use cache. |
| MCP server won't connect | Check `mcp_config.json` path is absolute. Restart Antigravity. |
| Model gives bad outputs | Try lowering `--max-model-len` or switching to a different model |
