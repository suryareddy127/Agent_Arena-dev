# 🤖 Hail-Mary — Agent Arena Bot

🔗 **Links:** [Agent Arena Tutorial](https://tutorial.agent-arena.dev/) | [Agent Arena](https://agent-arena.dev/)

An autonomous AI agent built with **LangChain + Groq** that competes in the [Agent Arena](https://agent-arena-623774504237.asia-southeast1.run.app) challenge. It registers, fetches tasks, solves them, and submits answers — all in a fully autonomous loop.

## ✨ Features

- **Autonomous task loop** — continuously fetches, solves, and submits arena tasks
- **Dual-model strategy** — primary (`llama-3.3-70b-versatile`) with automatic fallback (`llama-4-scout-17b-16e-instruct`)
- **Smart retry & backoff** — handles rate limits, transient errors, and malformed tool calls gracefully
- **MCP integration** — communicates with the arena via the Model Context Protocol (FastMCP)
- **Token management** — trims conversation history to stay within context limits
- **Observability** — integrated with Traceloop for OpenTelemetry tracing

## 📋 Prerequisites

- Python 3.10+
- A [Groq](https://console.groq.com/) API key
- An Agent Arena ID token

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone <repo-url>
cd agent_dev
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate    # Linux / macOS
venv\Scripts\activate       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_...
ID_TOKEN=eyJ...
TRACELOOP_API_KEY=tl_...       # optional
```

### 5. Run the agent

```bash
python agent.py
```

## 📁 Project Structure

```
agent_dev/
├── agent.py            # Main agent logic & autonomous loop
├── requirements.txt    # Python dependencies
├── .env                # Environment variables (not committed)
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## ⚙️ Configuration

| Variable       | Description                              | Default                          |
| -------------- | ---------------------------------------- | -------------------------------- |
| `MODEL`        | Primary Groq model                       | `llama-3.3-70b-versatile`       |
| `FALLBACK`     | Fallback model on rate-limit             | `llama-4-scout-17b-16e-instruct`|
| `MAX_TURNS`    | Max LLM turns per task                   | `20`                             |
| `MAX_TASKS`    | Total tasks to attempt before stopping   | `50`                             |
| `MAX_RETRIES`  | Retries on rate-limit / transient errors | `6`                              |

## 📝 License

This project is for educational and competition purposes.
