# AgentQ v2 -- Execution Policy & Architecture Plan

## Purpose

This document defines the execution policy for AgentQ. It should guide
implementation by a coding agent.

## Vision

AgentQ is a local-first, LLM-first agent built with LangGraph, Qwen3,
ChromaDB, SQLite, and a Tool Registry.

### Core Principles

1.  Every response comes from the LLM.
2.  Use the simplest execution path.
3.  Planning is optional.
4.  Tools are only used when necessary.
5.  Memory is retrieved only when relevant.
6.  Store only valuable long-term knowledge.

## Execution Modes

### CHAT

Use for greetings, explanations, opinions, emotional support, and
reasoning.

Pipeline: User -\> LLM -\> Final Answer

No planner, no tools, no semantic memory, no reviewer.

### TOOL

Use when one tool is sufficient.

Pipeline: User -\> LLM decides tool -\> Execute Tool -\> LLM formats
result

No planner unless escalation is required.

### WORKFLOW

Use for multi-step tasks.

Pipeline: Planner -\> Executor -\> Reviewer (if needed) -\> Synthesizer

## Routing Examples

  Query               Mode
  ------------------- ----------
  Hello               CHAT
  I feel low          CHAT
  Explain LangGraph   CHAT
  15+27               TOOL
  Read README.md      TOOL
  Build REST API      WORKFLOW

## Memory Policy

Retrieve semantic memory only when: - Continuing previous work - User
references earlier context - Stored knowledge improves the answer

Never retrieve memory for greetings, casual chat, or emotional support.

## Memory Storage

Store: - Projects - Code - Documents - User preferences - Important
facts

Do not store: - Greetings - Small talk - Thanks - Casual conversation

Importance: - \<0.3 Ignore - 0.3-0.7 Session only - \>0.7 Persist

## Tool Policy

Before every tool call ask: Can the LLM answer directly?

If yes, do not use a tool.

Use the minimum number of tools necessary.

## Planning Policy

Only plan when: - Multiple dependent steps exist - Tool outputs depend
on previous steps - Verification is required

Never plan greetings or emotional conversations.

## Reviewer Policy

Use reviewer only when: - Tool failure - Low confidence - Multi-step
verification - Code validation

## Emotional Support

Respond directly with empathy. Never invoke planning, tools, or
unrelated memory.

## Logging

Console: - Thinking... - Using Tool... - Done.

Detailed diagnostics go to log files.

## Recommended Architecture

User ↓ Execution Router ├── CHAT ├── TOOL └── WORKFLOW ↓ Memory Manager
├── SQLite ├── ChromaDB └── Documents

## Acceptance Criteria

-   LLM answers all conversations.
-   No planner for chat.
-   No tools unless required.
-   Memory retrieval is relevance-based.
-   Only high-value memories enter ChromaDB.
-   Clean console output.

## Implementation Order

1.  Execution Router
2.  CHAT mode
3.  TOOL mode
4.  WORKFLOW mode
5.  Memory Manager
6.  Tool Registry
7.  Reviewer optimization
8.  Importance scoring
9.  Logging improvements
10. Additional tools

This document is the authoritative execution policy for AgentQ v2.
