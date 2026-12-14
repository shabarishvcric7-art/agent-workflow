Confirmed. Share this with UI. One correction from the earlier note: chat SSE uses /sse/chat, not /sse.
Auth
Login:
POST /auth/login
Content-Type: application/json
Payload:
{
  "identifier": "admin",
  "password": "admin123"
}
Response:
{
  "status": "success",
  "access_token": "<jwt_token>",
  "token_type": "bearer",
  "user": {
    "user_id": 1,
    "username": "admin",
    "email": "admin@example.com",
    "full_name": "Default Admin"
  }
}
Use this token for workspace APIs:
Authorization: Bearer <jwt_token>
External integration session (systems outside AgentOS):
POST /api/v1/sessions
Content-Type: application/json
X-App-Token: <api token copied once from the AgentOS deployment history by the workflow owner>
Payload (optional):
{
  "client_name": "billing-bot"
}
Response:
{
  "status": "success",
  "access_token": "<session token>",
  "token_type": "bearer",
  "expires_in": 86400,
  "data": { "user_id": 2000000000, "username": "external-integration", "role": "Integration", "project_id": 1, "template_id": 1 }
}
Use access_token as Authorization: Bearer on every other API, and data.user_id wherever user_id is taken.
The response also includes an "api" block listing what to call next (method, path, parameters):
create_workspace, list_workspaces, send_message, stream_answer, chat_history, list_conversations, refresh_session.
Those paths are relative to the app base URL you called /sessions on.
401 = wrong token. 503 = this deployment has no API token (redeploy from AgentOS).
Chat SSE
Chat has two endpoints.
Open stream:
GET /sse/chat?event_id=1
Accept: text/event-stream
Response: text/event-stream
SSE event format:
event: message
data: {...}
Send chat message:
POST /sse/chat
Content-Type: application/json
Payload:
{
  "query": "User message here",
  "user_id": 1,
  "template_id": 1,
  "project_id": 1,
  "event_id": 1,
  "workspace_id": 1,
  "category_id": 1
}
Required:
query
Optional:
user_id, default 1
template_id, defaults to exported template id
project_id, defaults to exported project id
event_id; if not provided, backend creates a new event
workspace_id
category_id
POST response:
{
  "status": "success",
  "event_id": 1,
  "message_id": "<uuid>",
  "stream_url": "/sse/chat?event_id=1"
}
UI flow:
Call POST /sse/chat.
Read stream_url from response.
Open EventSource(stream_url) or equivalent SSE client.
Workspace APIs
All workspace APIs require:
Authorization: Bearer <jwt_token>
Create workspace:
POST /workspace/create
Content-Type: application/json
Payload:
{
  "name": "My Workspace",
  "template_id": 1,
  "project_id": 1,
  "description": "Optional workspace description"
}
Response:
{
  "status": "success",
  "message": "Workspace created successfully",
  "data": {
    "id": 1,
    "user_id": 1,
    "project_id": 1,
    "template_id": 1,
    "event_id": null,
    "name": "My Workspace",
    "description": "Optional workspace description",
    "context": {},
    "launch_url": null,
    "is_active": true,
    "created_at": "...",
    "updated_at": "..."
  }
}
List workspaces:
GET /workspace/list?project_id=1&is_active=true&limit=50&offset=0
Optional query params:
project_id
app_id
is_active
limit, default 50
offset, default 0
Get workspace:
GET /workspace/{workspace_id}
Update workspace:
PUT /workspace/{workspace_id}
Content-Type: application/json
Payload:
{
  "name": "Updated Workspace",
  "description": "Updated description",
  "is_active": true
}
Update context:
PUT /workspace/{workspace_id}/context
Content-Type: application/json
Payload:
{
  "context": {
    "key": "value"
  }
}
Delete workspace:
DELETE /workspace/{workspace_id}?hard_delete=false
hard_delete=false soft deletes by setting is_active=false.
hard_delete=true permanently deletes the row.

1:57 PM









Add to chat
