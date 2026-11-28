"""Node 2: Deliberate Node for Chat Agent.

Executes MetaMo cognitive deliberation cycle, evaluating drives, modulators,
and action routing. Builds dynamic system prompt and formats multi-turn history.
"""

import time
import json
import re
import logging
from typing import Dict, Any, List

from google.genai import types

from app.core.ai_cascade import generate_content_cascade
from app.infrastructure.mcp.client_manager import MCPClientManager
from app.agents.supervisor.metamo.controller import MetaMoController
from app.agents.supervisor.metamo.eval_logger import RunLogger
from app.agents.supervisor.orchestrator import STYLE_PROMPTS, SYSTEM_BASE_PROMPT
from app.agents.supervisor.context_budget import format_history_for_genai
from app.agents.memory.retriever import format_memories_for_prompt
from app.agents.chat_agent.state import ChatAgentState

logger = logging.getLogger("uvicorn.error")

TOOL_KEYWORDS = (
    "issue", "pr", "pull request", "repo", "repository", "github", "git",
    "branch", "commit", "code", "file", "diff", "task", "requirement",
    "conflict", "database", "neo4j", "subgraph", "scope", "out of scope",
    "use case", "use cases", "document", "documents", "spec", "specification",
    "srs", "pdf", "overview", "architecture", "component", "service",
    "dependency", "dependencies", "trace", "graph", "connect", "connection",
    "relate", "relationship", "neighbor", "neighbors", "create", "open", "bug",
    "inspect", "investigate", "fix", "ticket", "close", "comment", "update"
)

PLANNER_SYSTEM_PROMPT = """You are Hayyuu AI's Autonomous Engineering Planner.
Analyze the user's inquiry, workspace domain context, and available tools.
Determine if external tools (GitHub, Neo4j, documents, tasks) are required to answer the query accurately.

CRITICAL ENGINEERING PLANNING RULES:
1. Secret, URL & Configuration Discovery:
   - When searching for exposed URLs, database connections, credentials, or environment secrets:
     DO NOT rely solely on `search_code`, because GitHub's code search API deliberately ignores and excludes `.env` files and dotfiles from its search index.
     Instead, plan to:
     a) Inspect repository structure or directory contents using `get_file_contents(path="")` to discover subdirectories (e.g. `backend/`, `server/`).
     b) Specifically inspect environment and config files (e.g. `backend/.env`, `.env`, `docker-compose.yaml`, `server.js`, `package.json`) using `get_file_contents`.

2. Document Semantic Search, Scope & Use Cases:
   - When the user asks about project scope, in-scope/out-of-scope boundaries, main use cases, objectives, narrative specifications, or uploaded document contents:
     DO NOT rely solely on `list_project_requirements` (which only holds database requirement rows, not document narrative).
     Instead, ALWAYS plan to invoke `search_project_documents(query="...")` to perform semantic vector search across document text chunks.
     If reading consecutive document chapters or sections, invoke `get_document_chunks(document_id="...")`.

3. Architectural Relationships & Interactive Graph Traversal:
   - When the user asks about system architecture, components, services, or dependency connections:
     a) Discover starting entry nodes using `find_graph_nodes(query="...")` or by passing known names.
     b) Actively step and explore relationships using `navigate_graph_node(node_identifier="...", direction="OUTGOING"|"INCOMING")` to inspect adjacent nodes and their descriptions without guessing.
     c) For multi-hop dependency chains connecting two distant components or requirements, use `trace_graph_path(start_node="...", end_node="...")`.

4. Action Execution & Issue/Task Creation:
   - When the user asks to CREATE, REPORT, or OPEN an issue, task, or pull request (e.g. "inspect the issue and create an issue on github with recommendation", "open an issue", "create a task"):
     You MUST plan a multi-step sequence containing both the inspection AND the creation action:
     - Step 1: Inspect/gather context (e.g. using `get_file_contents`, `search_code`, or `search_project_documents`).
     - Step 2: Invoke the action tool (e.g. `create_issue` for GitHub issues, `create_project_task` for project tasks, `create_pull_request` for PRs).
     NEVER stop after inspection when the user explicitly ordered an issue or task to be created!

5. Read-Only Issue & PR Inquiries:
   - For listing or viewing existing issues or PRs without creating new ones, use `list_issues` (with state='all' or 'open') and `get_issue`.

6. Code Architecture & Implementation:
   - Combine `search_code` and `get_file_contents` to read actual file bodies.

If tools are NOT needed (e.g. conversational greetings, questions about user profile/name, or facts already fully detailed in Domain Context), output:
{
  "reasoning": "Direct conversational response",
  "needs_tools": false,
  "steps": []
}

If tools ARE needed, break down the investigation into 1 to 4 sequential, goal-oriented steps:
{
  "reasoning": "Explain what needs to be discovered or verified",
  "needs_tools": true,
  "steps": [
    {
      "id": "step_1",
      "description": "Specific sub-goal to achieve",
      "tool_hint": "name of the most suitable tool"
    }
  ]
}

Return strictly valid JSON.
"""


async def _generate_plan(
    user_query: str,
    domain_context: str,
    action_key: str
) -> Dict[str, Any]:
    """Generates an explicit investigation plan using the unified cascade engine."""
    q_lower = user_query.lower()
    has_keywords = any(kw in q_lower for kw in TOOL_KEYWORDS)
    is_action_tool = action_key in (
        "act_search", "act_verify", "act_synthesize", "act_analyze_conflict",
        "act_plan_tasks", "act_extract_requirements", "act_decompose"
    )

    if not has_keywords and not is_action_tool:
        return {"reasoning": "Conversational query", "needs_tools": False, "steps": []}

    tool_names = []
    try:
        mcp_mgr = MCPClientManager.get_instance()
        if not mcp_mgr or not mcp_mgr.available_tools:
            mcp_mgr = MCPClientManager()
            await mcp_mgr.connect_all()
        if mcp_mgr and mcp_mgr.available_tools:
            if isinstance(mcp_mgr.available_tools, list):
                tool_names = [t["name"] for t in mcp_mgr.available_tools if isinstance(t, dict) and "name" in t]
            elif isinstance(mcp_mgr.available_tools, dict):
                tool_names = list(mcp_mgr.available_tools.keys())
    except Exception as mcp_err:
        logger.warning(f"[ChatAgent: deliberate] MCP tool discovery in planner: {mcp_err}")

    tools_str = ", ".join(tool_names) if tool_names else (
        "list_issues, get_issue, create_issue, update_issue, search_code, get_file_contents, "
        "search_project_documents, get_document_chunks, navigate_graph_node, find_graph_nodes, "
        "trace_graph_path, list_project_repositories, list_project_tasks, create_project_task, "
        "list_pull_requests, create_pull_request"
    )

    prompt_content = f"""User Query: "{user_query}"

{domain_context}

Available Tools:
{tools_str}
"""
    try:
        resp = await generate_content_cascade(
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt_content)])],
            config=types.GenerateContentConfig(
                system_instruction=PLANNER_SYSTEM_PROMPT,
                temperature=0.1,
                response_mime_type="application/json"
            ),
            timeout_seconds=35.0
        )
        if resp and resp.text:
            cleaned = resp.text.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```[a-z]*\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)
            parsed = json.loads(cleaned)
            steps = parsed.get("steps", [])
            for i, step in enumerate(steps, 1):
                if not step.get("id"):
                    step["id"] = f"step_{i}"
                step["status"] = "pending"
                step["result_summary"] = None
            return {
                "reasoning": parsed.get("reasoning", ""),
                "needs_tools": bool(steps),
                "steps": steps
            }
        raise RuntimeError("Planner received empty response from AI cascade")
    except Exception as plan_err:
        logger.error(f"[ChatAgent: deliberate] Planning generation failed with true error: {plan_err}")
        # Completely remove fallback planner: raise the true model error
        raise RuntimeError(f"Planner failed to generate execution plan: {plan_err}") from plan_err


async def deliberate_node(state: ChatAgentState) -> Dict[str, Any]:
    """Node 2: MetaMo deliberation, cognitive decision routing, and prompt assembly."""
    t0 = time.time()
    user_query = state["user_query"]
    thread_id = state["thread_id"]
    budgeted = state.get("budgeted_context", {})
    tier1 = budgeted.get("tier1_chat_history", [])
    kg_context = budgeted.get("kg_context", "")
    cog_state = state.get("cognitive_state", {})

    # 1. Execute MetaMo deliberation
    controller = MetaMoController()
    deliberation = await controller.deliberate(
        user_query=user_query,
        chat_history=tier1,
        kg_context=kg_context,
        state=cog_state
    )

    latency_ms = (time.time() - t0) * 1000.0

    # 2. Log evaluation telemetry out-of-band for developers
    try:
        run_logger = RunLogger()
        run_logger.log_turn(
            thread_id=thread_id,
            turn=int(cog_state.get("turn_count", 0)) + 1,
            query=user_query,
            action=deliberation["action"],
            style_modifier=deliberation["style_modifier"],
            score_top3=deliberation["score_top3"],
            reason=deliberation["reason"],
            cognitive_state=cog_state,
            latency_ms=latency_ms
        )
    except Exception as log_err:
        logger.debug(f"[ChatAgent: deliberate] Telemetry logging bypassed: {log_err}")

    # 3. Build dynamic action directive
    action_key = deliberation.get("action", "act_respond_direct")
    action_directive = ""
    if action_key == "act_clarify":
        action_directive = "\n\nACTION: Ambiguity is high. Ask 1-3 targeted, high-impact clarifying questions before taking irreversible actions."
    elif action_key == "act_search":
        action_directive = "\n\nACTION: Retrieve and ground facts from project specifications and documentation to address the user's technical inquiry."
    elif action_key in ("act_extract_requirements", "act_plan_tasks", "act_decompose"):
        action_directive = "\n\nACTION: Provide a structured breakdown of requirements or task plan for the engineering request."
    elif action_key == "act_verify":
        action_directive = "\n\nACTION: Perform rigorous verification and conflict detection across technical specifications."
    elif action_key == "act_synthesize":
        action_directive = "\n\nACTION: Synthesize complex requirements, architectural components, and data flows."

    # 4. Build user profile context
    user_profile = state.get("user_profile")
    user_profile_text = ""
    if user_profile:
        fn = user_profile.get("fullName") or ""
        un = user_profile.get("userName") or ""
        em = user_profile.get("email") or ""
        user_profile_text = f"<user_profile>\nUser's Full Name: {fn}\nUsername: {un}\nEmail: {em}\n</user_profile>"

    # 5. Format episodic memories
    memories = state.get("episodic_memories", [])
    mem_formatted = format_memories_for_prompt(memories) if memories else ""
    episodic_block = f"Long-Term User Preferences & Decisions:\n{mem_formatted}" if mem_formatted else ""

    # 6. Build dynamic system instruction with rich domain context (repos, docs, knowledge graph)
    domain_parts = []
    if kg_context:
        domain_parts.append(kg_context)

    connected_repos = state.get("connected_repositories", [])
    if connected_repos:
        repo_lines = ["Connected GitHub Repositories:"]
        for r in connected_repos:
            repo_lines.append(f"- Repository: {r.get('fullName') or r.get('name')} (URL: {r.get('htmlUrl')}, Default Branch: {r.get('defaultBranch', 'main')})")
        domain_parts.append("\n".join(repo_lines))

    project_docs = state.get("project_documents", [])
    if project_docs:
        doc_lines = ["Project Documents:"]
        for d in project_docs:
            doc_lines.append(f"- Document: {d.get('name')} ({d.get('fileType')}, Status: {d.get('status')})")
        domain_parts.append("\n".join(doc_lines))

    domain_context_str = ("Domain Context:\n" + "\n\n".join(domain_parts)) if domain_parts else ""

    style_key = deliberation.get("style_modifier", "style_balanced")
    style_directive = STYLE_PROMPTS.get(style_key, STYLE_PROMPTS["style_balanced"])

    system_instruction = SYSTEM_BASE_PROMPT.format(
        user_profile_context=user_profile_text,
        style_directive=style_directive,
        domain_context=domain_context_str,
        episodic_memory_context=episodic_block
    ) + action_directive

    # 7. Format multi-turn conversational history for Gemini
    gemini_contents = format_history_for_genai(tier1, user_query)
    # Maintain a clean text copy for final streaming synthesis (strictly no function calls)
    synthesis_contents = list(gemini_contents)

    # 8. Plan -> Do: Formulate explicit investigation plan
    plan_data = await _generate_plan(
        user_query=user_query,
        domain_context=domain_context_str,
        action_key=action_key
    )
    steps = plan_data.get("steps", [])
    needs_tools = plan_data.get("needs_tools", False) and len(steps) > 0

    return {
        "deliberation_action": deliberation["action"],
        "deliberation_reason": deliberation["reason"],
        "style_modifier": deliberation["style_modifier"],
        "score_top3": deliberation["score_top3"],
        "signals": deliberation["signals"],
        "fast_lane": deliberation["fast_lane"],
        "system_instruction": system_instruction,
        "gemini_contents": gemini_contents,
        "synthesis_contents": synthesis_contents,
        "needs_tools": needs_tools,
        "investigation_plan": steps,
        "current_plan_step_idx": 0,
        "is_plan_complete": not needs_tools,
        "structured_evidence": "",
        "status": "planned" if needs_tools else "deliberated"
    }
