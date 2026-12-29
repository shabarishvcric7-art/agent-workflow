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

#### Sessions for a signed-in Microsoft user (token exchange)

For a calling system that signs its users in with Microsoft. It opens a session
that **is** that user - their access, their MCP tools, on-behalf-of servers
(SharePoint, Graph, Databricks, ...) running as them - by OAuth 2.0 token
exchange (RFC 8693).

One-time setup in Entra (per AgentOS environment):

1. The AgentOS app registration exposes the delegated scope
   `api://<agentos-client-id>/access_as_user`, with **Who can consent: Admins
   only**, so a user can never consent to an unknown app on their own.
2. The calling system's own app registration is added under **Expose an API ->
   Authorized client applications** of the AgentOS registration (or granted
   admin consent). Once per calling app.

One-time setup in AgentOS: when deploying the workflow, switch on **Token
exchange** and enter the calling system's Microsoft application (client) ID(s),
at most 10. Token exchange works only for the client IDs listed on the
workflow's current deployment (the token's `azp`, or `appid` for v1 tokens);
with none listed the app has no token exchange. A redeploy keeps the IDs the
form shows.

Then, per user:

1. The calling system's server gets a token for AgentOS on-behalf-of its
   signed-in user, e.g. MSAL
   `acquire_token_on_behalf_of(user_token, ["api://<agentos-client-id>/access_as_user"])`.
2. It exchanges that token here:

```bash
curl -X POST https://<app>/api/v1/sessions/token \
  -H "Content-Type: application/x-www-form-urlencoded" \
  --data-urlencode "grant_type=urn:ietf:params:oauth:grant-type:token-exchange" \
  --data-urlencode "subject_token=<the Entra token>" \
  --data-urlencode "subject_token_type=urn:ietf:params:oauth:token-type:access_token" \
  --data-urlencode "client_secret=aosapp_..." \
  --data-urlencode "client_name=ticket-desk"
```

The API token may travel as `X-App-Token` instead of `client_secret`, and the
body may be JSON. The app passes both tokens to AgentOS
(`POST /api/v1/agent/builder/auth/launch/token-exchange`), which checks the API
token against the workflow's current deployment and the Microsoft token against
Entra: signed for the AgentOS tenant, addressed to AgentOS, carrying
`access_as_user`, unexpired, requested by a listed client ID. The user is the
AgentOS account linked to the token's Entra object id (`oid`), never matched by
sign-in name or email: a user who has never signed in to AgentOS is refused
until they do. They must be active, and pass the same check as a launch (the
workflow's groups, and every agent and datasource under it).

Group memberships are saved when the user signs in to AgentOS in a browser.
If that was more than 7 days ago (`TOKEN_EXCHANGE_GROUP_MAX_AGE_DAYS` on the
platform), the exchange is refused with `403` until they sign in once in a
browser, so a removal from an Entra group cannot be outlived.

The answer carries `access_token` (send it as `Authorization: Bearer`),
`expires_in`, and `data` with the user's `user_id`, `username`, `email` and
`role`. The session is re-checked against AgentOS on every chat turn like a
launched one. On-behalf-of tools get the user's company sign-in for this session
only: AgentOS redeems the presented token on-behalf-of the user and keeps the
result with the session (about an hour), never in the user's own sign-in for
the rest of the platform. `data.sso_available` is `false` when Entra would not
redeem it; on-behalf-of tools then fail, and a fresh exchange restores them.
Every session issued is recorded as an `app_user_session_issued` event naming
the user, the deployment and the calling client ID.

Errors use OAuth's shape (`{"error": ..., "error_description": ...}`):
`400 unsupported_grant_type` / `invalid_request`, `401 invalid_client` (API
token), `401 invalid_grant` (Microsoft token), `403 access_denied` (token
exchange off for the app, client ID not listed, user unknown, inactive, groups
not refreshed or not allowed), `503 temporarily_unavailable`.

`POST /sessions` no longer accepts `user` (an email): anyone holding the API
token could have named anyone. It answers `400` with a pointer here.

#### Sessions for any other user (sign-in redirect)

For a calling system whose users do not sign in with Microsoft. The user signs
in to AgentOS themselves and approves; the calling system gets a one-time code
for a session that **is** that user. OAuth 2.0 authorization code with PKCE
(RFC 6749, RFC 7636).

One-time setup: when deploying the workflow in AgentOS, switch on **Sign-in
redirect** and enter the calling system's callback URL(s), e.g.
`https://tickets.rockwellautomation.com/agentos/callback`. Absolute `https`
(plain `http` only for `localhost`), matched exactly, at most 10, and only on
the hosts the platform allows (`SIGN_IN_REDIRECT_ALLOWED_HOSTS`, default
`*.rockwellautomation.com`; narrowing it also retires URLs registered before).
A redeploy keeps the URLs the form shows; without any, the app has no sign-in
redirect.

Then, per user:

1. The calling system makes a random `code_verifier` (43-128 characters) and a
   `state`, keeps both, and sends the user's browser to:

```
https://<app>/api/v1/sessions/authorize?response_type=code
  &redirect_uri=<a registered URL>
  &code_challenge=<BASE64URL(SHA256(code_verifier))>
  &code_challenge_method=S256
  &state=<state>
```

2. The browser goes on to AgentOS. The user signs in there if they have to,
   sees which app is asking, that it will act as them (naming the connected
   tools that use their own sign-in) and for how long, and where they will be
   sent, and chooses **Allow** or **Cancel**. They come back to `redirect_uri` with `code` and `state`, or
   with `error=access_denied`. A URL that is not registered is refused with
   `400` and the browser is sent nowhere.
3. The calling system checks `state`, then redeems the code from its server
   (within 5 minutes, once):

```bash
curl -X POST https://<app>/api/v1/sessions/token \
  -H "Content-Type: application/x-www-form-urlencoded" \
  --data-urlencode "grant_type=authorization_code" \
  --data-urlencode "code=<code>" \
  --data-urlencode "redirect_uri=<the same registered URL>" \
  --data-urlencode "code_verifier=<code_verifier>" \
  --data-urlencode "client_secret=aosapp_..."
```

The app passes the code, verifier and its API token to AgentOS
(`POST /api/v1/agent/builder/auth/launch/code-exchange`), which checks that the
code is unused, was issued for this deployment and redirect URL, and that the
verifier matches; the user must still pass the same check as a launch. The
answer is the same as the token exchange's. On-behalf-of tools use the company
sign-in the user approved from (`data.sso_available`).

A wrong or reused code, verifier or redirect URL is `401 invalid_grant`; a code
is spent by its first redeem, right or wrong. A redeploy between the sign-in and
the redeem also spends it.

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
