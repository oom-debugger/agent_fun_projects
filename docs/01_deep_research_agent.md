# Deep Research Agent

A multi-agent system that takes a research question and autonomously produces a polished, cited research report.

## What It Does

Build a **multi-agent system** that takes a user's research question (e.g., *"Compare the environmental impact of lithium-ion vs. solid-state batteries"*) and autonomously:

1. **Plans** a research strategy (what to search, what sub-questions to answer)
2. **Researches** the topic using web search, Wikipedia, and academic APIs
3. **Writes** a structured, cited report
4. **Reviews** the report for accuracy, completeness, and quality
5. **Revises** based on the review feedback
6. Outputs a final **Markdown/PDF report** with inline citations

---

## Architecture

```mermaid
graph TD
    User["👤 User Input<br/>(Research Question)"]
    
    subgraph Orchestrator["🧠 Orchestrator Agent (Planning)"]
        Plan["Decompose question<br/>into sub-tasks"]
        Merge["Merge findings<br/>into report outline"]
    end
    
    subgraph Research["🔍 Researcher Agent (Tool Use)"]
        Search["Web Search Tool<br/>(Tavily / SerpAPI)"]
        Wiki["Wikipedia API"]
        Scrape["URL Scraper"]
    end
    
    subgraph Writer["✍️ Writer Agent"]
        Draft["Generate structured<br/>Markdown report"]
        Cite["Inline citation<br/>formatting"]
    end
    
    subgraph Critic["🔎 Critic Agent (Reflection)"]
        Review["Fact-check claims<br/>against sources"]
        Score["Quality scoring<br/>(LLM-as-Judge)"]
        Feedback["Revision<br/>instructions"]
    end
    
    User --> Orchestrator
    Plan --> Research
    Research --> Merge
    Merge --> Writer
    Writer --> Critic
    Feedback -->|"Revision Loop<br/>(max 3 iterations)"| Writer
    Score -->|"Pass threshold?"| Output["📄 Final Report"]
    
    style Orchestrator fill:#1a1a2e,stroke:#e94560,color:#fff
    style Research fill:#1a1a2e,stroke:#0f3460,color:#fff
    style Writer fill:#1a1a2e,stroke:#533483,color:#fff
    style Critic fill:#1a1a2e,stroke:#e94560,color:#fff
```

## Design Pattern Coverage

| Pattern | How It's Used |
|---|---|
| **Planning** | Orchestrator breaks the research question into sub-questions and creates a search plan |
| **Tool Use** | Researcher agent calls web search APIs, scrapes URLs, queries Wikipedia |
| **Multi-Agent** | 4 distinct agents (Orchestrator, Researcher, Writer, Critic) communicate via structured messages |
| **Reflection** | Critic agent reviews the draft, scores it, and provides revision feedback; Writer iterates until quality threshold is met |

## LLM vs Tool Responsibility Matrix

> **Note:** Not everything needs a tool. The LLM itself handles all *reasoning* tasks. Tools are only for *external I/O* — things the LLM literally cannot do (fetch a webpage, call an API, write a file).

| Action | Who Does It? | How? |
|---|---|---|
| Decompose question into sub-questions | **LLM** (Orchestrator) | A prompt that says "break this into 3-5 sub-questions" → returns structured JSON |
| Decide what to search for | **LLM** (Orchestrator) | Part of the planning prompt — LLM generates search queries |
| Actually search the web | **Tool** | You write a `search_web(query) → list[results]` function |
| Actually scrape a URL | **Tool** | You write a `scrape_url(url) → str` function |
| Decide *which* URLs to scrape | **LLM** (Researcher) | LLM picks the most relevant URLs from search results |
| Merge findings into an outline | **LLM** (Orchestrator) | Prompt with all findings in context → returns outline |
| Write the report | **LLM** (Writer) | Prompt with outline + findings → returns Markdown |
| Critique the report | **LLM** (Critic) | Prompt that reviews draft for quality → returns score + feedback JSON |
| Format citations / export PDF | **Code** | Pure Python post-processing, no LLM needed |

**Rule of thumb:** If it requires *judgment/language*, the LLM does it. If it requires *fetching data or side effects*, a tool does it.

## Skills Coverage Matrix

| Skill | ✅ | How It's Done |
|---|---|---|
| ReAct Loop | ✅ | `while` loop: LLM reasons → picks tool → you execute → feed result back → repeat |
| Custom Tool Definition | ✅ (3+ tools) | Python functions (`search_web`, `scrape_url`, `search_wikipedia`) or MCP servers |
| State Management | ✅ (graph state) | `AgentState` dataclass passed between agent functions |
| Multi-Agent Orchestration | ✅ (4 agents) | 4 Python functions with different system prompts, called in sequence |
| Question Decomposition | ✅ | LLM call + few-shot prompting (1-2 examples in system prompt → structured JSON output) |
| LLM-as-Judge Evaluation | ✅ | Critic agent scores draft 0-10 via LLM call with rubric in system prompt |
| Human-in-the-Loop | ✅ (approve report) | `input()` prompt before final output — user can approve or request changes |
| Iterative Refinement | ✅ (revision loop) | `while score < threshold and revisions < max` loop between Writer and Critic |
| Tool Calling (OpenAI-style) | ✅ (Tier 2) | Define tools as JSON schemas, LLM returns `tool_calls`, you execute and feed back |
| Demo-able Output | ✅ (PDF report) | Python post-processing: Markdown → PDF via `weasyprint` |

---

## Implementation Guide

### 1. Shared State — the `AgentState` dataclass

All agents read from and write to a single shared state object. This is the "memory" that flows through the pipeline.

```python
@dataclass
class AgentState:
    question: str                          # Original user question
    sub_questions: list[str] = field(default_factory=list)  # From Orchestrator
    search_queries: list[str] = field(default_factory=list) # From Orchestrator
    findings: list[Finding] = field(default_factory=list)    # From Researcher
    outline: str = ""                      # From Orchestrator (merge step)
    draft: str = ""                        # From Writer
    critique: str = ""                     # From Critic
    score: float = 0.0                     # From Critic
    revision_count: int = 0                # Loop counter
    sources: list[Source] = field(default_factory=list)  # Accumulated citations
```

### 2. Tool Implementation

You need 3 tools: **web search**, **URL scraper**, and optionally **Wikipedia**. Implement them as plain Python functions. (For MCP-based tool implementation, see [Colab LLM + MCP Setup](03_colab_llm_mcp_setup.md).)

```bash
pip install tavily-python httpx trafilatura wikipedia-api
```

```python
from tavily import TavilyClient
import httpx
import trafilatura
import wikipediaapi

# --- Search Tool ---
tavily_client = TavilyClient(api_key="your-tavily-key")  # free at tavily.com

def search_web(query: str) -> list[dict]:
    """Search the web and return top results."""
    resp = tavily_client.search(query, max_results=5)
    return resp["results"]  # [{title, url, content}, ...]

# --- Scrape Tool ---
def scrape_url(url: str) -> str:
    """Extract clean text from a URL."""
    html = httpx.get(url, follow_redirects=True, timeout=10).text
    return trafilatura.extract(html) or ""

# --- Wikipedia Tool (optional) ---
wiki = wikipediaapi.Wikipedia("ResearchAgent/1.0", "en")

def search_wikipedia(topic: str) -> str:
    """Get Wikipedia summary for a topic."""
    page = wiki.page(topic)
    if page.exists():
        return page.summary[:3000]
    return f"No Wikipedia article found for '{topic}'"

# --- Tool Registry ---
TOOL_REGISTRY = {
    "search_web": search_web,
    "scrape_url": scrape_url,
    "search_wikipedia": search_wikipedia,
}
```

### 3. Orchestrator Agent (Planning)

This is a **single LLM call** with structured output. No tools needed. No fine-tuning needed — a system prompt with one few-shot example is sufficient.

#### Do I need prompt tuning / fine-tuning?

**No.** Question decomposition is one of the easiest tasks for modern LLMs.

| Technique | When needed | This project? |
|---|---|---|
| **Few-shot prompting** (1-2 examples in system prompt) | Always — cheap, effective baseline | ✅ This is all you need |
| **Prompt tuning / fine-tuning** | When generic prompting consistently fails on your domain | ❌ Overkill |
| **Chain-of-thought** | Complex multi-step reasoning (math, logic) | ❌ Decomposition is simple |
| **DSPy-style auto-optimization** | When you have hundreds of evaluation examples | ❌ Cool but unnecessary |

#### Message Ordering: System → User → Assistant

Every LLM call uses a **messages array** with distinct roles:

```
┌─────────────────────────────────────────────────┐
│  messages = [                                    │
│    { role: "system",    ... },  ← WHO you are    │
│    { role: "user",      ... },  ← WHAT to do     │
│    { role: "assistant", ... },  ← LLM response   │
│  ]                                               │
└─────────────────────────────────────────────────┘
```

- **System prompt** comes **FIRST** — defines the agent's identity, rules, and few-shot examples
- **User prompt** comes **AFTER** — contains the actual research question (dynamic input)
- The LLM responds as **assistant**

#### Full Implementation

```python
# The system prompt — static, defined once, includes few-shot example
ORCHESTRATOR_SYSTEM_PROMPT = """You are a research planner. 
Given a research question, decompose it into 3-5 focused sub-questions 
and generate a search query for each.

Example:
Question: "What are the pros and cons of remote work?"
Output:
{
  "sub_questions": [
    "What are the productivity effects of remote work?",
    "How does remote work affect employee mental health?",
    "What are the cost implications for companies?",
    "How does remote work impact team collaboration?"
  ],
  "search_queries": [
    "remote work productivity studies 2024",
    "remote work mental health effects research",
    "remote work cost savings companies",
    "remote work team collaboration challenges"
  ]
}

Rules:
- Sub-questions should be independent and collectively cover the topic
- Search queries should be specific and web-search-friendly
- Always respond in valid JSON
"""

def orchestrator_plan(state: AgentState) -> AgentState:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},  # ← FIRST: identity + examples
            {"role": "user", "content": state.question},                # ← SECOND: the actual question
        ],
        response_format={"type": "json_object"},
    )
    parsed = json.loads(response.choices[0].message.content)
    state.sub_questions = parsed["sub_questions"]
    state.search_queries = parsed["search_queries"]
    return state
```

> **Tip:** The Orchestrator doesn't call any tools. It's pure LLM reasoning. The "planning" pattern is just a well-structured prompt that produces a plan as structured data.

### 4. Researcher Agent (Tool Use + ReAct)

The Researcher Agent is the **most complex agent** in the system. It's not a single call — it's a **multi-step loop** that alternates between LLM reasoning and tool execution. This is where the **ReAct pattern** (Reason → Act → Observe) lives.

#### What happens step-by-step

```
For EACH sub-question from the Orchestrator:

  ┌─────────────┐
  │  LLM Call 1  │  "What should I search for?"        (Reasoning)
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  Tool Call   │  search_web(query) → results         (Acting)
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  LLM Call 2  │  "Which of these results look        (Reasoning)
  │              │   relevant? Which URLs to scrape?"
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  Tool Call   │  scrape_url(url) → page text         (Acting)
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  LLM Call 3  │  "Summarize what I learned.          (Reasoning)
  │              │   Do I have enough info?"
  └──────┬──────┘
         ▼
      Save findings → next sub-question
```

#### How many calls does this make?

| Step | Call Type | Count per sub-question |
|---|---|---|
| Generate/refine search query | LLM call | 1 |
| Execute search | Tool call | 1 |
| Pick best results from search | LLM call | 1 |
| Scrape selected URLs | Tool call(s) | 2–3 |
| Summarize findings | LLM call | 1 |
| **Total per sub-question** | | **~3 LLM + ~3 Tool = ~6 calls** |
| **Total for 4 sub-questions** | | **~24 calls** |

> **Note:** This is why free API rate limits matter. With Groq's free tier (~30 RPM), a full research run takes ~1 minute. With Google AI Studio (~15 RPM), ~2 minutes. Both are fine for a demo.

#### Tier 1 Implementation: Direct Function Calls (Start Here)

In this version, **your code controls the flow** — you decide when to search and when to scrape. The LLM only makes decisions about *content* (which URLs look good, what to summarize).

```python
RESEARCHER_SYSTEM_PROMPT = """You are a research assistant. 
You will be given search results for a specific question.
Your job is to:
1. Pick the 2-3 most relevant URLs to read in full
2. Explain why each URL is relevant

Respond in JSON: {"urls": ["url1", "url2"], "reasoning": "..."}
"""

def researcher(state: AgentState) -> AgentState:
    for i, query in enumerate(state.search_queries):
        sub_q = state.sub_questions[i]
        
        # STEP 1: Tool call — search the web
        results = search_web(query)
        
        # STEP 2: LLM call — pick which results to deep-dive
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": RESEARCHER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {sub_q}\n\nSearch results:\n{format_results(results)}"},
            ],
            response_format={"type": "json_object"},
        )
        picks = json.loads(response.choices[0].message.content)
        
        # STEP 3: Tool calls — scrape each selected URL
        for url in picks["urls"]:
            text = scrape_url(url)
            if text:
                state.findings.append(Finding(
                    sub_question=sub_q,
                    query=query,
                    url=url,
                    text=text[:3000],  # truncate to avoid context overflow
                ))
                state.sources.append(Source(url=url))
    
    return state
```

> **Tip:** Tier 1 is perfectly valid for a course project. You still demonstrate Tool Use (the agent calls external APIs) and multi-step reasoning (LLM picks URLs). The "fixed pipeline" structure is easier to debug and explain.

#### Tier 2 Implementation: LLM-Controlled Tool Calling (More Impressive)

In this version, the **LLM decides** which tool to call at each step. You define available tools as JSON schemas, and the LLM's response says "I want to call search_web with query='...'". Your code executes whatever the LLM asks for.

This is how real production agents work (ChatGPT, Claude, etc.).

**Step A: Define tools as JSON schemas for the LLM:**

```python
RESEARCHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for information. Use this when you need to find sources on a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "scrape_url",
            "description": "Fetch and extract the full text content from a URL. Use this to read a specific webpage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to scrape"
                    }
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_finding",
            "description": "Save a research finding. Call this when you have gathered enough info to answer a sub-question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sub_question": {"type": "string"},
                    "summary": {"type": "string", "description": "Key facts found"},
                    "source_urls": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["sub_question", "summary", "source_urls"]
            }
        }
    }
]
```

**Step B: The ReAct loop — LLM reasons, you execute:**

```python
# Map tool names → actual Python functions
TOOL_REGISTRY = {
    "search_web": search_web,
    "scrape_url": scrape_url,
    "save_finding": lambda **kwargs: kwargs,  # just returns the data
}

def researcher_react(state: AgentState) -> AgentState:
    # Build initial message with all sub-questions
    messages = [
        {"role": "system", "content": """You are a research agent. 
You have tools to search the web and scrape URLs.
For each sub-question, search for information, read relevant pages, 
then call save_finding with your summary.
Work through ALL sub-questions one at a time."""},
        {"role": "user", "content": f"Research these questions:\n" + 
            "\n".join(f"- {q}" for q in state.sub_questions)},
    ]
    
    MAX_STEPS = 20  # safety limit
    for step in range(MAX_STEPS):
        # LLM decides what to do next
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=RESEARCHER_TOOLS,
            tool_choice="auto",  # LLM picks the tool (or says "done")
        )
        msg = response.choices[0].message
        messages.append(msg)  # add LLM's response to history
        
        # If no tool calls, LLM is done
        if not msg.tool_calls:
            break
        
        # Execute each tool the LLM asked for
        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)
            
            print(f"  🔧 Step {step}: {fn_name}({fn_args})")
            
            # Execute the tool
            result = TOOL_REGISTRY[fn_name](**fn_args)
            
            # If it's a save_finding call, store in state
            if fn_name == "save_finding":
                state.findings.append(Finding(**result))
            
            # Feed tool result back to LLM (it needs to see what happened)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result) if isinstance(result, (dict, list)) 
                           else str(result)[:3000],  # truncate long scrapes
            })
    
    return state
```

> **Important:** The key difference between Tier 1 and Tier 2:
> - **Tier 1:** Your code says "search, then pick, then scrape" (you control flow)
> - **Tier 2:** The LLM says "I want to search for X" → you execute → LLM sees result → LLM says "Now scrape this URL" → you execute → ... (LLM controls flow)
>
> **Tier 2 is the "real" ReAct pattern** and more impressive, but Tier 1 is simpler and perfectly acceptable. Start with Tier 1, upgrade to Tier 2 if time allows.

### 5. Writer Agent

Pure LLM call — takes the findings and produces a report.

```python
def writer(state: AgentState) -> AgentState:
    prompt = f"""
    Write a well-structured research report answering: {state.question}
    
    Use ONLY the findings below as your source material.
    Include inline citations as [1], [2], etc.
    
    {'Previous critique to address: ' + state.critique if state.critique else ''}
    
    Findings:
    {format_findings(state.findings)}
    
    Output format: Markdown with ## sections
    """
    state.draft = llm.chat(prompt)
    state.revision_count += 1
    return state
```

### 6. Critic Agent (Reflection)

The critic reviews the draft and produces a score + actionable feedback.

```python
def critic(state: AgentState) -> AgentState:
    prompt = f"""
    You are a research report reviewer. Evaluate this draft on:
    1. Accuracy — are claims supported by the provided sources?
    2. Completeness — does it answer all sub-questions?
    3. Clarity — is it well-structured and readable?
    4. Citations — are sources properly cited?
    
    Sub-questions to answer: {state.sub_questions}
    
    Draft:
    {state.draft}
    
    Respond in JSON:
    {{
        "score": 0-10,
        "strengths": ["..."],
        "weaknesses": ["..."],
        "revision_instructions": "specific changes to make"
    }}
    """
    review = json.loads(llm.chat(prompt, response_format="json"))
    state.score = review["score"]
    state.critique = review["revision_instructions"]
    return state
```

### 7. Main Pipeline — Wiring It All Together

```python
def run_research_pipeline(question: str) -> str:
    state = AgentState(question=question)
    
    # Phase 1: Planning
    state = orchestrator_plan(state)
    print(f"📋 Plan: {len(state.sub_questions)} sub-questions")
    
    # Phase 2: Research
    state = researcher(state)
    print(f"🔍 Found {len(state.findings)} sources")
    
    # Phase 3: Write → Critique → Revise loop
    MAX_REVISIONS = 3
    QUALITY_THRESHOLD = 7
    
    while state.revision_count < MAX_REVISIONS:
        state = writer(state)
        state = critic(state)
        print(f"📝 Revision {state.revision_count}: score={state.score}/10")
        
        if state.score >= QUALITY_THRESHOLD:
            print("✅ Quality threshold met!")
            break
    
    # Phase 4: Format final output
    return format_final_report(state)
```

> **This is the entire agent system in ~150 lines of Python.** No framework needed. The patterns are:
> - **Planning** = Orchestrator LLM call
> - **Tool Use** = search_web() + scrape_url()
> - **Multi-Agent** = 4 separate functions with distinct system prompts
> - **Reflection** = while loop with Critic scoring

---

## Tech Stack

| Component | Technology | Why |
|---|---|---|
| **Framework** | Pure Python (no LangGraph needed) | Build from scratch for maximum learning |
| **LLM** | See [Colab LLM + MCP Setup](03_colab_llm_mcp_setup.md) | Multiple free options available |
| **Search Tool** | [Tavily](https://tavily.com/) (free tier) | Purpose-built for AI agent search |
| **Scraping** | `httpx` + `trafilatura` | Extract clean text from URLs |
| **Output** | Markdown → PDF via `weasyprint` | Polished deliverable |
| **UI (optional)** | Streamlit or Gradio | Quick demo interface |

---

## Implementation Roadmap

### Phase 1: Foundation (Day 1)
- [ ] Set up Python project
- [ ] Install dependencies (`openai`, `tavily-python`, `httpx`, `trafilatura`)
- [ ] Create a simple single-agent that can search the web and return results
- [ ] Verify tool-calling works end-to-end

### Phase 2: Multi-Agent Pipeline (Day 2–3)
- [ ] Define the `AgentState` dataclass
- [ ] Implement the **Orchestrator** (question decomposition)
- [ ] Implement the **Researcher** (search + scrape tools)
- [ ] Implement the **Writer** (report generation from findings)
- [ ] Wire up the pipeline

### Phase 3: Reflection Loop (Day 3–4)
- [ ] Implement the **Critic** (quality review + scoring)
- [ ] Add conditional: if score < threshold → route back to Writer
- [ ] Add max iteration guard (cap at 3 revisions)
- [ ] Test the full loop end-to-end

### Phase 4: Polish & Evaluation (Day 5–6)
- [ ] Add citation formatting in the final report
- [ ] Implement PDF export
- [ ] Build a simple Streamlit/Gradio UI for demo
- [ ] Create 3–5 benchmark questions and evaluate output quality

### Phase 5: Documentation & Presentation (Day 7)
- [ ] Write a README with architecture diagram
- [ ] Prepare a demo script
- [ ] Document design decisions and lessons learned
