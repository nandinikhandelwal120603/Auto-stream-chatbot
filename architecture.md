# Architecture Breakdown (200 Words)

The AutoStream Agent is built using a **state-machine architecture** orchestrated by **LangGraph**. This design ensures robust control over the conversation flow, critical for managing "Social-to-Lead" transitions without premature tool triggering.

### Core Components:
1.  **Orchestration (LangGraph):** The workflow is defined as a directed acyclic graph (DAG) where nodes represent logical steps like "Chatbot Logic" and "Tool Execution." The state persists via a `MemorySaver` checkpointer, allowing the agent to maintain context over 5-6 turns as required.
2.  **Intent & RAG Logic:** Instead of a simple prompt, the agent uses dynamic tool binding. When a user asks about pricing or policies, the agent identifies this as a retrieval intent. It pulls data from a local `knowledge_base.json`, ensuring responses are grounded in company facts rather than hallucinations.
3.  **Lead Capture Pipeline:** A specialized node handles high-intent users wanting to "sign up." The logic is constrained: the `mock_lead_capture` tool only activates once the state contains a valid Name, Email, and Platform.
4.  **Interface Layer:** A Flask backend serves a modern web interface. It communicates via JSON payloads, handling the chat logic asynchronously and providing a streaming-like TTS experience by converting AI text responses into high-quality audio chunks using OpenAI’s TTS-1 model.
