# Code Review Agent

A multi-agent system that takes a GitHub PR URL and autonomously produces a structured code review using specialist reviewers.

## What It Does

Build a **multi-agent system** that takes a GitHub PR URL and autonomously:

1. **Fetches** the PR diff and file changes using the GitHub API
2. **Plans** a review strategy based on file types and change scope
3. **Reviews** each file change through specialist agents (security, logic, style)
4. **Aggregates** specialist reviews into a unified report with severity ratings
5. Outputs a final **structured code review** with approve/request-changes verdict

---

## Architecture

```mermaid
graph TD
    User["👤 User Input<br/>(GitHub PR URL)"]
    
    subgraph Planner["🧠 Planner Agent"]
        Analyze["Analyze file types<br/>+ change scope"]
        Strategy["Create review strategy<br/>(which specialists needed)"]
    end
    
    subgraph Fetcher["🔍 Fetcher Agent (Tool Use)"]
        GH["GitHub API<br/>(fetch PR diff)"]
        Files["Read changed files<br/>(full content)"]
    end
    
    subgraph Specialists["👥 Specialist Reviewers (Multi-Agent)"]
        Security["🔒 Security Reviewer<br/>(injection, auth, secrets)"]
        Logic["🧩 Logic Reviewer<br/>(bugs, edge cases)"]
        Style["🎨 Style Reviewer<br/>(naming, patterns, DRY)"]
    end
    
    subgraph Supervisor["🔎 Supervisor Agent (Reflection)"]
        Aggregate["Merge specialist<br/>reviews"]
        Score["Severity scoring<br/>(critical/warning/info)"]
        Final["Generate final<br/>review document"]
    end
    
    User --> Fetcher
    Fetcher --> Planner
    Strategy --> Specialists
    Security --> Supervisor
    Logic --> Supervisor
    Style --> Supervisor
    Final --> Output["📄 Code Review Report"]
    
    style Planner fill:#1a1a2e,stroke:#e94560,color:#fff
    style Fetcher fill:#1a1a2e,stroke:#0f3460,color:#fff
    style Specialists fill:#1a1a2e,stroke:#533483,color:#fff
    style Supervisor fill:#1a1a2e,stroke:#e94560,color:#fff
```

## Design Pattern Coverage

| Pattern | How It's Used |
|---|---|
| **Planning** | Planner analyzes the PR diff and decides which specialist reviewers to invoke |
| **Tool Use** | Fetcher calls GitHub API to get PR diff and full file contents |
| **Multi-Agent** | 3 specialist reviewers (Security, Logic, Style) + Planner + Supervisor = 5 agents |
| **Reflection** | Supervisor checks for conflicting reviews, resolves disagreements, scores severity |

## How Components Map from Research System → Code Review Agent

If you've already read the [Deep Research Agent](01_deep_research_agent.md) guide, here's how each component translates:

| Component | Research System | Code Review Agent |
|---|---|---|
| **Planning** | Decompose question → sub-questions | Analyze PR → decide which specialists to invoke |
| **Tool Use** | search_web(), scrape_url() | fetch_pr_diff(), read_file_content() |
| **Multi-Agent** | Orchestrator, Researcher, Writer, Critic | Planner, Fetcher, 3 Specialists, Supervisor |
| **Reflection** | Critic scores report → revision loop | Supervisor checks for conflicting reviews, scores severity |
| **State** | AgentState with findings, draft, score | ReviewState with diff, file_changes, reviews, final_report |
| **Output** | Markdown research report | Structured code review with severity ratings |

---

## Implementation Guide

### 1. Shared State

```python
from dataclasses import dataclass, field

@dataclass
class FileChange:
    filename: str
    language: str          # "python", "javascript", etc.
    diff: str              # the actual diff text
    full_content: str      # full file for context

@dataclass
class ReviewComment:
    file: str
    line: int
    severity: str          # "critical", "warning", "info"
    category: str          # "security", "logic", "style"
    message: str
    suggestion: str        # suggested fix

@dataclass
class ReviewState:
    pr_url: str
    pr_title: str = ""
    pr_description: str = ""
    file_changes: list[FileChange] = field(default_factory=list)
    review_strategy: dict = field(default_factory=dict)  # which specialists to run
    specialist_reviews: dict[str, list[ReviewComment]] = field(default_factory=dict)
    final_report: str = ""
    overall_verdict: str = ""  # "approve", "request_changes", "comment"
```

### 2. Tools — GitHub API

```bash
pip install httpx openai
```

```python
import httpx
import base64

GITHUB_TOKEN = "your-github-token"  # personal access token (fine-grained)

def fetch_pr_diff(pr_url: str) -> dict:
    """Fetch PR metadata and diff from GitHub API."""
    # Parse owner/repo/number from URL
    # e.g., "https://github.com/owner/repo/pull/123"
    parts = pr_url.rstrip("/").split("/")
    owner, repo, number = parts[-4], parts[-3], parts[-1]
    
    headers = {"Authorization": f"token {GITHUB_TOKEN}"}
    
    # Get PR metadata
    meta = httpx.get(
        f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}",
        headers=headers
    ).json()
    
    # Get diff
    diff = httpx.get(
        f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}",
        headers={**headers, "Accept": "application/vnd.github.v3.diff"}
    ).text
    
    return {
        "title": meta["title"],
        "body": meta.get("body", ""),
        "diff": diff,
        "owner": owner,
        "repo": repo,
        "head_sha": meta["head"]["sha"],
    }

def read_file_content(owner: str, repo: str, path: str, ref: str) -> str:
    """Read full file content from GitHub for context."""
    resp = httpx.get(
        f"https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={ref}",
        headers={"Authorization": f"token {GITHUB_TOKEN}"}
    )
    return base64.b64decode(resp.json()["content"]).decode()

TOOL_REGISTRY = {
    "fetch_pr_diff": fetch_pr_diff,
    "read_file_content": read_file_content,
}
```

### 3. Planner Agent (Planning)

Analyzes the PR and decides which specialist reviewers to invoke.

```python
PLANNER_SYSTEM_PROMPT = """You are a code review planner.
Given a PR diff, analyze the changes and decide which specialist reviewers are needed.

Consider:
- File types changed (.py, .js, .sql, etc.)
- Nature of changes (new feature, bug fix, refactor, config change)
- Risk areas (auth, database, API endpoints, user input handling)

Respond in JSON:
{
    "summary": "Brief description of what this PR does",
    "specialists_needed": {
        "security": true/false,
        "logic": true/false,
        "style": true/false
    },
    "focus_areas": ["list of specific things to watch for"],
    "risk_level": "low/medium/high"
}
"""

def planner_agent(state: ReviewState) -> dict:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": f"PR: {state.pr_title}\n\nDiff:\n{state.file_changes[0].diff[:5000]}"},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)
```

### 4. Specialist Reviewers (Multi-Agent)

Each specialist has a **different system prompt** focused on their area of expertise. Same function structure, different "personality."

```python
SECURITY_SYSTEM_PROMPT = """You are a security-focused code reviewer.
Look for: SQL injection, XSS, hardcoded secrets, improper auth checks,
insecure deserialization, path traversal, SSRF, missing input validation.

For each issue found, respond in JSON:
{"comments": [{"file": "...", "line": 0, "severity": "critical|warning|info", 
  "message": "...", "suggestion": "..."}]}
"""

LOGIC_SYSTEM_PROMPT = """You are a logic-focused code reviewer.
Look for: off-by-one errors, null/undefined handling, race conditions,
incorrect branching, missing error handling, edge cases, resource leaks.

For each issue found, respond in JSON:
{"comments": [{"file": "...", "line": 0, "severity": "critical|warning|info",
  "message": "...", "suggestion": "..."}]}
"""

STYLE_SYSTEM_PROMPT = """You are a style-focused code reviewer.
Look for: naming conventions, code duplication (DRY), function length,
unclear variable names, missing docstrings, inconsistent formatting.

For each issue found, respond in JSON:
{"comments": [{"file": "...", "line": 0, "severity": "info|warning",
  "message": "...", "suggestion": "..."}]}
"""

def run_specialist(system_prompt: str, state: ReviewState) -> list[ReviewComment]:
    """Generic specialist reviewer — same structure, different prompt."""
    all_diffs = "\n\n".join(
        f"### {fc.filename}\n```diff\n{fc.diff}\n```" 
        for fc in state.file_changes
    )
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Review this PR:\n{all_diffs}"},
        ],
        response_format={"type": "json_object"},
    )
    parsed = json.loads(response.choices[0].message.content)
    return [ReviewComment(**c) for c in parsed.get("comments", [])]
```

### 5. Supervisor Agent (Reflection)

Merges specialist reviews, resolves conflicts, and produces the final verdict.

```python
SUPERVISOR_SYSTEM_PROMPT = """You are a senior code review supervisor.
You receive reviews from multiple specialist reviewers (security, logic, style).

Your job:
1. Merge all reviews into a unified report
2. Remove duplicate findings
3. Resolve any conflicting assessments
4. Assign an overall verdict: "approve", "request_changes", or "comment"
5. Order findings by severity (critical first)

Respond in Markdown format with sections for each severity level.
End with: **Verdict: [approve|request_changes|comment]**
"""

def supervisor_agent(state: ReviewState) -> str:
    # Format all specialist reviews
    reviews_text = ""
    for category, comments in state.specialist_reviews.items():
        reviews_text += f"\n### {category.title()} Review\n"
        for c in comments:
            reviews_text += f"- [{c.severity}] {c.file}:{c.line} — {c.message}\n"
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT},
            {"role": "user", "content": f"PR: {state.pr_title}\n\nSpecialist Reviews:\n{reviews_text}"},
        ],
    )
    return response.choices[0].message.content
```

### 6. Main Pipeline

```python
def run_code_review(pr_url: str) -> str:
    state = ReviewState(pr_url=pr_url)
    
    # Phase 1: Fetch PR data (Tool Use)
    print("🔍 Fetching PR...")
    pr_data = fetch_pr_diff(pr_url)
    state.pr_title = pr_data["title"]
    state.file_changes = parse_diff(pr_data["diff"])
    print(f"   Found {len(state.file_changes)} changed files")
    
    # Phase 2: Plan review strategy (LLM - Planning)
    print("🧠 Planning review strategy...")
    state.review_strategy = planner_agent(state)
    print(f"   Risk level: {state.review_strategy.get('risk_level', 'unknown')}")
    
    # Phase 3: Fan out to specialists (Multi-Agent)
    specialists = state.review_strategy.get("specialists_needed", {})
    
    if specialists.get("security"):
        print("🔒 Running security review...")
        state.specialist_reviews["security"] = run_specialist(SECURITY_SYSTEM_PROMPT, state)
    
    if specialists.get("logic"):
        print("🧩 Running logic review...")
        state.specialist_reviews["logic"] = run_specialist(LOGIC_SYSTEM_PROMPT, state)
    
    if specialists.get("style"):
        print("🎨 Running style review...")
        state.specialist_reviews["style"] = run_specialist(STYLE_SYSTEM_PROMPT, state)
    
    total_comments = sum(len(c) for c in state.specialist_reviews.values())
    print(f"   Total findings: {total_comments}")
    
    # Phase 4: Supervisor aggregates + resolves conflicts (Reflection)
    print("📋 Supervisor generating final report...")
    state.final_report = supervisor_agent(state)
    
    return state.final_report
```

---

## Tech Stack

| Component | Technology | Why |
|---|---|---|
| **Framework** | Pure Python | Build from scratch for maximum learning |
| **LLM** | See [Colab LLM + MCP Setup](03_colab_llm_mcp_setup.md) | Multiple free options |
| **GitHub API** | `httpx` + GitHub REST API v3 | Fetch diffs and file content |
| **Output** | Markdown | Structured review document |
| **Auth** | GitHub Personal Access Token | Fine-grained, free |

---

## Implementation Roadmap

### Phase 1: Foundation (Day 1)
- [ ] Set up Python project
- [ ] Create GitHub Personal Access Token
- [ ] Implement `fetch_pr_diff()` and `read_file_content()` tools
- [ ] Test fetching a real PR diff

### Phase 2: Specialist Agents (Day 2–3)
- [ ] Define `ReviewState` dataclass
- [ ] Implement Planner agent
- [ ] Implement Security, Logic, and Style specialist reviewers
- [ ] Test each specialist on a sample diff

### Phase 3: Supervisor + Pipeline (Day 3–4)
- [ ] Implement Supervisor agent
- [ ] Wire up the full pipeline
- [ ] Test on 3–5 real PRs from open-source repos

### Phase 4: Polish (Day 5–6)
- [ ] Add line-level comment precision
- [ ] Build a simple CLI or Streamlit UI
- [ ] Add support for posting review comments back to GitHub via API

### Phase 5: Documentation (Day 7)
- [ ] Write README with architecture diagram
- [ ] Prepare demo using a public PR
- [ ] Document design decisions
