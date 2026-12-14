# Standalone Exported Template Application

This is an auto-generated standalone application exported from a template. It runs independently with all configurations loaded from JSON.

## Features

- **HTTP + SSE API**: Stateless chat submission with real-time Server-Sent Events streaming
- **Multi-Agent System**: Supervisor coordinates multiple specialized agents
- **JSON-Based Configuration**: All agent and template configurations loaded from JSON
- **Database Integration**: PostgreSQL/SQLite support for chat history and events
- **Celery Tasks**: Background processing for enrichment, summarization, and media processing
- **MCP Tools**: Integration with Model Context Protocol for extended capabilities
- **Docker Support**: Ready-to-deploy Docker image

## Architecture

```
standalone_app/
├── app.py                      # Main FastAPI application
├── celery_config.py           # Celery configuration
├── celery_tasks.py            # Background tasks
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Docker image definition
├── docker-compose.yml         # Docker Compose configuration
├── .env.example               # Environment variables template
├── data/
│   └── template_config.json   # Template and agent configuration
├── logs/                      # Application logs
└── src/
    ├── db/                    # Database modules
    │   └── psql/
    │       ├── database.py    # Database connection
    │       └── schemas/
    │           └── builder/
    │               └── models/
    │                   └── __init__.py  # SQLAlchemy models
    ├── utility/
    │   └── json_parser.py     # Response parsing utilities
    └── llm_models/            # LLM integrations
        ├── openai/            # OpenAI/Azure OpenAI
        └── ollama/            # Ollama integration
```

## Configuration

### Environment Variables

Copy `.env.example` to `.env` and configure:

```bash
# Database
DATABASE_URL=postgresql://user:password@localhost:5432/agent_db
DB_SCHEMA=public

# LLM Provider (openai or ollama)
LLM_PROVIDER=openai
TEMPERATURE=0.1

# OpenAI/Azure OpenAI
OPENAI_API_KEY=your_openai_key
OPENAI_MODEL=gpt-4o
# OR for Azure
AZURE_API_KEY=your_azure_key
AZURE_API_BASE=https://your-endpoint.openai.azure.com/
AZURE_API_VERSION=2024-02-15-preview
MODEL_NAME=gpt-4o

# Ollama (if using)
OLLAMA_MODEL=llama3
OLLAMA_BASE_URL=http://localhost:11434

# Redis for Celery
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_CELERY_DB=0

# Server
HOST=0.0.0.0
PORT=8000

# External API token (hash only; set by the AgentOS deploy)
APP_ACCESS_TOKEN_HASH=
APP_EXTERNAL_SESSION_TTL_SECONDS=86400
```

### Template Configuration (data/template_config.json)

The JSON file contains:
- **template**: Supervisor prompt and metadata
- **agents**: Array of agent configurations with prompts, tools, and guardrails
- **mcp_servers**: MCP server configurations for tool access
- **metadata**: Original template and app IDs

## Installation

### Local Setup

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Configure environment**:
```bash
cp .env.example .env
# Edit .env with your settings
```

3. **Initialize database**:
```bash
# Database tables are created automatically on first run
```

4. **Run the application**:
```bash
python app.py
```

5. **Run Celery worker** (optional, for background tasks):
```bash
celery -A celery_config worker --loglevel=info
```

### Docker Setup

1. **Build the image**:
```bash
docker build -t standalone-app .
```

2. **Run with Docker Compose**:
```bash
docker-compose up -d
```

This starts:
- FastAPI application
- Celery worker
- Redis (if not external)
- PostgreSQL (if not external)

## API Endpoints

### REST Endpoints

- `GET /` - Application info and available endpoints
- `GET /health` - Health check
- `POST /api/v1/sessions` - Open a session with the app's API token (external systems)
- `GET /sse/chat?event_id={event_id}` - Open the SSE stream for a conversation
- `POST /sse/chat` - Submit a chat turn for background processing

### Authentication

There are three ways to obtain a session; every other endpoint accepts the
resulting token as `Authorization: Bearer <token>` (the browser flows also set
an HttpOnly cookie).

| Who | How | Endpoint |
| --- | --- | --- |
| A person launching the app from AgentOS | Launch code bridged to the platform | `GET /api/v1/auth/launch/consume/{code}` |
| A local account of this app | Username and password | `POST /api/v1/auth/login` |
| A system outside AgentOS | The app's API token | `POST /api/v1/sessions` |

#### External integration sessions

AgentOS issues one API token per deploy of the workflow and shows it **once**,
in the deployment history, to the workflow's owner (not to admins). The app
only holds its SHA-256 hash (`APP_ACCESS_TOKEN_HASH`), so the token cannot be
recovered from the deployment; redeploying issues a new one.

**Endpoint**: `POST /api/v1/sessions` (also `/sessions`)

Send the token in the `X-App-Token` header or as `{"app_token": "..."}` in
the body. `client_name` is an optional label for the calling system.

```bash
curl -X POST https://<app>/api/v1/sessions \
  -H "X-App-Token: aosapp_..." \
  -H "Content-Type: application/json" \
  -d '{"client_name": "billing-bot"}'
```

**Response**:
```json
{
  "status": "success",
  "access_token": "<session token>",
  "token_type": "bearer",
  "expires_in": 86400,
  "data": {
    "user_id": 2000000000,
    "username": "external-integration",
    "role": "Integration",
    "client_name": "billing-bot",
    "project_id": 1,
    "template_id": 12,
    "expires_at": 1758700000
  }
}
```

The response also carries an `api` block listing the endpoints an integration
needs next, each with its method, path and parameters: create and list
workspaces, send a message, stream the answer, read a conversation back, list
conversations, and refresh the session. Paths there are relative to the app's
base URL, the same one used for `/sessions`, because a path-routed deployment
cannot see its own base. That block is the intended way to discover this API:
the generated OpenAPI schema lives at the backend root, which a gateway-fronted
deployment does not forward.

Then call any API with `Authorization: Bearer <access_token>`, passing the
returned `user_id` wherever a body or query takes one. Renew with
`POST /api/v1/auth/refresh`; the session is bounded by
`APP_SESSION_MAX_LIFETIME_SECONDS` like every other.

Responses: `401` for a wrong token, `503` when the deployment has no token
(deployed before this feature, or run outside AgentOS with
`APP_ACCESS_TOKEN_HASH` unset).

Such a session carries no AgentOS identity: like a local login, it cannot use
MCP servers that require the platform credential.

#### Sessions for a named user

Add `user`, the AgentOS email of the person the calling system acts for, and
the session is that person's instead:

```bash
curl -X POST https://<app>/api/v1/sessions   -H "X-App-Token: aosapp_..."   -H "Content-Type: application/json"   -d '{"user": "jane.doe@example.com", "client_name": "billing-bot"}'
```

The app passes the token and the email to AgentOS
(`POST /api/v1/agent/builder/auth/launch/user-session`), which checks the
token against the workflow's current deployment and runs the same check as a
launch: the user must exist, be active, and be allowed to run the app (the
workflow's groups, and every agent and datasource under it). The answer is
the user's own session - `data` carries their `user_id`, `username`, `email`
and `role` - with the same MCP credential a launch gives, re-checked against
AgentOS on every chat turn like a launched session.

On-behalf-of MCP servers then act as that user. They need the user's company
sign-in, which AgentOS keeps from the user's own sign-ins: `data.sso_available`
is `false` when the user has not signed in to AgentOS with their company
account recently, and such tools fail until they do.

Responses: `401` for a wrong token, `403` when the user is unknown, inactive
or not allowed to run the app, `503` when the app has no
`AGENTOS_PLATFORM_BASE_URL` or AgentOS cannot be reached.

### SSE Chat API

Open the stream first:

**Endpoint**: `GET http://localhost:8000/sse/chat?event_id={event_id}`

Then submit the message:

**Endpoint**: `POST http://localhost:8000/sse/chat`

**Request Format**:
```json
{
  "event_id": 1,
  "user_id": 1,
  "query": "Your question or request here"
}
```

**POST Response Format**:
```json
{
  "status": "success",
  "message": "Message accepted",
  "data": {
    "message_id": "uuid",
    "event_id": 1
  }
}
```

**SSE Event Types**:
- `token`
- `tool_start`
- `tool_end`
- `done`
- `error`

**Final `done` Payload**:
```json
{
  "response": {
    "text_response": {
      "format": "markdown",
      "data": "Response text here"
    },
    "chart_response": {},
    "diagram_response": {},
    "image_response": {},
    "chat_id": 123
  },
  "message_id": "uuid"
}
```

### Resume after a cut (platform only)

The AgentOS platform records a turn that was cut short (a work budget, a
model-call limit, the context limit, or the user's Stop) and offers
**Continue** to resume it exactly where it stopped (`turn_cut` frames,
`resume_cut_id`). This app does not:

- It sends no `turn_cut` frame and takes no `resume_cut_id`; the frontend has
  no cut notice.
- Only two cuts can happen here, and both end the turn as before:
  - **Model-call limit** (a member's or the supervisor's): the turn ends with
    the answer so far; sending "continue" carries on from the open plan items.
  - **Context limit**: an `error` frame; narrow the request and send it again.
- There is no work budget, and no Stop route: the frontend's Stop only stops
  reading the stream; the turn runs to its end on the server.

Exact resume would need the platform's cut record, claim and re-entry ported
here (about 1,300 lines, plus a Stop route and the notice in the frontend);
it is not planned. `supervisor_planning.py` still carries the `turn_cut`
channel (it is byte-identical to the platform's), but nothing in the app
writes it.

## Usage Example

### Python Client

```python
import json
import requests
from sseclient import SSEClient

event_id = 1
stream = SSEClient(f"http://localhost:8000/sse/chat?event_id={event_id}")

requests.post(
    "http://localhost:8000/sse/chat",
    json={"event_id": event_id, "user_id": 1, "query": "Hello, can you help me?"},
    timeout=30,
)

for event in stream.events():
    data = json.loads(event.data)
    if event.event == "token":
        print(data["token"], end="", flush=True)
    if event.event == "done":
        print("\nFinal:", data["response"]["text_response"]["data"])
        break
```

### JavaScript Client

```javascript
const eventId = 1;
const stream = new EventSource(`http://localhost:8000/sse/chat?event_id=${eventId}`);

stream.addEventListener('token', (event) => {
  const data = JSON.parse(event.data);
  console.log(data.token);
});

stream.addEventListener('done', (event) => {
  const data = JSON.parse(event.data);
  console.log(data.response.text_response.data);
  stream.close();
});

await fetch('http://localhost:8000/sse/chat', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ event_id: eventId, user_id: 1, query: 'Hello, can you help me?' })
});
```

## Background Tasks (Celery)

The application includes several background tasks:

1. **enrich_interaction**: Post-process chat interactions
2. **compress_state**: Compress large conversation histories
3. **generate_summary**: Generate conversation summaries
4. **process_media_upload**: Process uploaded media files

## Database Schema

### Events Table
- Stores conversation sessions
- Fields: event_id, template_id, project_id, title, description, status, priority

### EventChat Table
- Stores individual chat messages
- Fields: id, event_id, user_id, user_question, agent_response, created_at

### EventMedia Table
- Stores media attachments
- Fields: id, event_id, media_name, media_type, media_url

## Troubleshooting

### Common Issues

1. **Database connection errors**:
   - Check DATABASE_URL in .env
   - Ensure PostgreSQL is running
   - Verify credentials

2. **LLM errors**:
   - Verify API keys are set correctly
   - Check LLM_PROVIDER matches your configuration
   - Ensure model names are correct

3. **MCP tools not loading**:
   - Check MCP server configurations in template_config.json
   - Verify MCP servers are accessible
   - Check logs for connection errors

4. **SSE stream disconnects**:
  - Verify Redis is reachable because SSE frames are forwarded through Redis pub/sub
  - Check reverse proxy buffering and timeout settings
  - Open `GET /sse/chat` before calling `POST /sse/chat`

## Development

### Adding New Celery Tasks

1. Add task function to `celery_tasks.py`
2. Decorate with `@celery_app.task(name='task_name')`
3. Import in application code
4. Call with `.delay()` or `.apply_async()`

### Customizing Agent Behavior

Edit `data/template_config.json`:
- Modify agent prompts
- Add/remove tools
- Update tool configurations
- Change guardrails

### Adding New Dependencies

1. Add to `requirements.txt`
2. Rebuild Docker image if using Docker
3. Restart application

## Logs

Logs are written to:
- `logs/app.log` - Application logs
- Console output - Real-time logging

## License

This application is generated from a template export and inherits the original application's license.

## Support

For issues related to the standalone application, refer to the original template documentation or contact your system administrator.
