# AgentOS standalone app UI

The Angular 20 frontend that ships inside every deployed standalone app
(`agentbuilder-be/src/templates/standalone_app/frontend`). It replaces the
Angular 16 module-based app and follows the AgentOS-Frontend setup: standalone
components, functional interceptors, and the platform's own `ao-*` components
and design tokens (`src/app/shared/ui`, `src/app/shared/styles`) for every
control, with a light and a dark theme.

What it contains:

- **Auth** — credential and Microsoft SSO login (`src/app/auth/`), platform
  launch handling (legacy `?agentos_launch_code` in `app.component.ts`, cookie
  bootstrap in `auth.guard.ts`), CSRF / auth-error / encryption interceptors.
- **Workspace chat** — a workspace list (create / rename / delete), SSE-streamed
  agent runs in the shared chat shell with the thinking / plan / tool trace,
  multi-part response rendering (markdown, ECharts, mermaid source, images,
  prompt-search cards).
- **Run History** — runs list with filters, the solution graph (pan / zoom),
  approvals and the insights chat, for runtime apps.
- **Shell** — top bar with the theme switch and profile menu ("Back to AgentOS"
  for launched sessions), toast, loader, empty-state pages (404 / 401 / 403 /
  initializing).

## Run

```bash
npm install        # public registry only
npm start          # serves on :4200, proxies /api via proxy.conf.json
```

API paths are **base-relative** (`api/v1/agent/builder/...`, see
`src/environments/`). Behind the gateway the app is served under a subpath and
nginx forwards `<base>api/` to the backend, so a leading slash would escape the
subpath and hit the platform's own API.

## Build the image

```bash
docker build -f Dockerfile-webapp --build-arg APP_BASE_HREF=/app/ .
```

Every package comes from the public npm registry, so the build needs no token:
the Dockerfile copies `src/npmrc`, which only sets `legacy-peer-deps`.
`APP_BASE_HREF` and `BACKEND_URL` are also read at container start
(`nginx.conf.template` + the `<base href>` patch in the CMD), so one prebuilt
image can serve several path-routed apps.
