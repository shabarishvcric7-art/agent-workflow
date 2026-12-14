import { Injectable } from '@angular/core';
import { HttpClient, HttpErrorResponse, HttpParams } from '@angular/common/http';
import { Observable, firstValueFrom } from 'rxjs';
import { EnvironmentConfig } from '../../config';

export interface WorkspaceChatItem {
  id: number;
  name: string;
  description?: string;
  event_id?: string;
  template_id?: string;
  project_id?: string | number;
  is_active?: boolean;
}

type NullableId = string | number | null;

interface ApiResponse<T> {
  status: string;
  message?: string;
  data: T;
  total?: number;
}

export interface TraceFrame {
  event: 'thinking' | 'todo' | 'tool_start' | 'tool_end' | string;
  data: any;
}

export interface EventChatEntry {
  id: number;
  message: any;
  /** Persisted agent run trace (thinking / plan / tool frames). */
  trace?: TraceFrame[] | null;
  is_system?: boolean;
  timestamp?: string;
  username?: string;
}

export interface PromptResult {
  prompt_id: string;
  title: string;
  description: string;
  prompt: string;
  category: string;
  tags: string;
  access_type: string;
  visibility_scope: string;
  dept: string;
  difficulty: string;
  copy_count: number;
  score: number;
  relevance_score: number;
}

/** One finished turn of the workflow chat. */
export interface WorkflowAnswer {
  /** The conversation. Pass it back as `conversationId` to ask a follow-up. */
  eventId: string;
  /** The "done" frame's response: give it to <app-chat-response-renderer [response]>. */
  response: unknown;
}

/** One past question of a conversation with its answer. */
export interface WorkflowTurn {
  question: string;
  /** The stored answer: give it to <app-chat-response-renderer [response]>. Null while none was saved. */
  response: unknown;
  askedAt?: string;
}

export interface AskWorkflowOptions {
  /**
   * A name for this screen's conversation ('ask', 'digest'). The service
   * remembers it for the browser session: every question with the same name
   * continues one conversation, and `conversationHistory(name)` reads it back
   * after the user leaves the screen and returns, or reloads the page.
   */
  conversation?: string;
  /** The `eventId` of an earlier answer; leave out to start (or, with `conversation`, continue) one. */
  conversationId?: string;
  workspaceId?: string | number | null;
  /** Live frames on the way to the answer (thinking, todo, tool_start, tool_end, token, usage). */
  onFrame?: (type: string, data: Record<string, unknown>) => void;
  /** Abort to stop waiting (e.g. when the screen is closed). */
  signal?: AbortSignal;
  /** Silence, in milliseconds, after which the turn is given up. Any frame restarts it. */
  idleTimeoutMs?: number;
}

const ASK_IDLE_TIMEOUT_MS = 180000;

/** The parts of an answer that are charts. */
const CHART_PARTS = ['chart_response', 'graph_response'] as const;

/**
 * The charts of a workflow answer, or null when it has none.
 *
 * What comes back is itself a small answer holding only the chart parts, so it
 * can be stored as JSON ("Add to dashboard") and shown again later exactly as
 * it was: `<app-chat-response-renderer [response]="chartsOf(saved.chart)">`
 * (pass stored JSON through chartsOf again: it is untyped, and it may be
 * text). The renderer understands every shape the workflow sends ({ format, data }, a
 * bare ECharts option, a list of charts); screens never read those shapes or
 * draw them with echarts themselves. A text-only answer carries empty chart
 * parts ({} or []): that is "no chart", so offer "Add to dashboard" only when
 * this returns a value.
 */
export function chartsOf(response:unknown):Record<string, unknown> | null {
  let source:unknown = response;
  if (typeof source === 'string') {
    try {
      source = JSON.parse(source);
    } catch {
      return null;
    }
  }
  if (!source || typeof source !== 'object' || Array.isArray(source)) return null;
  const record = source as Record<string, unknown>;
  const found:Record<string, unknown> = {};
  for (const key of CHART_PARTS) {
    const part = record[key];
    if (!part || typeof part !== 'object') continue;
    if (Array.isArray(part) ? part.length > 0 : Object.keys(part).length > 0) found[key] = part;
  }
  if (Object.keys(found).length) return found;
  // An answer wrapped once more ({ response: {...} }), as some frames carry it.
  if ('response' in record) return chartsOf(record['response']);
  // One chart on its own (stored without its key): { format, data } or a bare ECharts option.
  const isChart = ['series', 'xAxis', 'yAxis', 'dataset', 'radar'].some((key) => {return key in record;})
    || (typeof record['format'] === 'string' && !!record['data'] && typeof record['data'] === 'object');
  return isChart ? { chart_response: record } : null;
}

@Injectable({
  providedIn: 'root',
})
export class WorkspaceChatService {
  // Single source of truth for the API base — the csrf interceptor matches on
  // this same value to decide which requests get auth headers, so a hardcoded
  // copy drifting out of sync here would silently un-authenticate every call.
  private readonly base = EnvironmentConfig.AGENTOS_API;

  constructor(private readonly http: HttpClient) {}

  listWorkspaces(projectId: string | number, limit = 10, offset = 0): Observable<ApiResponse<WorkspaceChatItem[]>> {
    const params = new HttpParams()
      .set('project_id', String(projectId))
      .set('limit', String(limit))
      .set('offset', String(offset))
      .set('is_active', 'true');

    return this.http.get<ApiResponse<WorkspaceChatItem[]>>(`${this.base}/workspace/list`, { params });
  }

  createWorkspace(payload: {
    name: string;
    description: string;
    project_id: string | number;
    template_id: string;
  }): Observable<ApiResponse<WorkspaceChatItem>> {
    return this.http.post<ApiResponse<WorkspaceChatItem>>(`${this.base}/workspace/create`, payload);
  }

  updateWorkspace(
    workspaceId: number | string,
    payload: { name: string; description: string; is_active: boolean },
  ): Observable<ApiResponse<WorkspaceChatItem>> {
    return this.http.put<ApiResponse<WorkspaceChatItem>>(`${this.base}/workspace/${workspaceId}`, payload);
  }

  deleteWorkspace(workspaceId: number | string, hardDelete = false): Observable<ApiResponse<unknown>> {
    const params = new HttpParams().set('hard_delete', String(hardDelete));
    return this.http.delete<ApiResponse<unknown>>(`${this.base}/workspace/${workspaceId}`, { params });
  }

  listEventChats(eventId: string, limit = 20, offset = 0): Observable<ApiResponse<EventChatEntry[]>> {
    const params = new HttpParams()
      .set('event_id', eventId)
      .set('limit', String(limit))
      .set('offset', String(offset));

    return this.http.get<ApiResponse<EventChatEntry[]>>(`${this.base}/events/chats`, { params });
  }

  getWorkspaceEvents(workspaceId: number | string): Observable<ApiResponse<any[]>> {
    const params = new HttpParams()
      .set('workspace_id', String(workspaceId))
      .set('limit', '1')
      .set('offset', '0');
    return this.http.get<ApiResponse<any[]>>(`${this.base}/events/list`, { params });
  }

  sendWorkspaceChat(payload: {
    template_id?: string;
    event_id?: NullableId;
    project_id: string | number;
    user_id: string;
    query: string;
    workspace_id?: NullableId;
    category_id?: NullableId;
    /** Attachment scope key; the backend joins chat-files on it at run time. */
    session_key?: string;
    /** Set when the user sends a message an artifact page proposed. */
    artifact_ref?: { artifact_id: string; version: number; data: Record<string, unknown> };
  }): Observable<any> {
    // Strip null/undefined event_id — backend creates a new event when omitted
    const body: Record<string, any> = {
      query: payload.query,
      user_id: payload.user_id,
      project_id: payload.project_id,
    };
    if (payload.template_id)   body['template_id']  = payload.template_id;
    if (payload.event_id)      body['event_id']      = payload.event_id;
    if (payload.workspace_id)  body['workspace_id']  = payload.workspace_id;
    if (payload.category_id)   body['category_id']   = payload.category_id;
    if (payload.session_key)   body['session_key']   = payload.session_key;
    if (payload.artifact_ref)  body['artifact_ref']  = payload.artifact_ref;
    return this.http.post(`${this.base}/templates/sse/chat`, body);
  }

  getWorkspaceSseUrl(eventId: string): string {
    const params = new URLSearchParams({ event_id: String(eventId) });
    return `${this.base}/templates/sse/chat?${params.toString()}`;
  }

  /**
   * Ask the workflow one question and get its answer: the one way a screen
   * runs the workflow or chats with it. It sends the turn, reads the answer
   * stream with the signed-in user's session and resolves with the "done"
   * frame's response; it rejects with an Error whose message says what went
   * wrong. The conversation id always comes from the back end, never from a
   * workspace or from the caller's own numbering.
   */
  async askWorkflow(question: string, options: AskWorkflowOptions = {}): Promise<WorkflowAnswer> {
    const query = question.trim();
    if (!query) throw new Error('Enter a question before sending.');
    const userId = sessionStorage.getItem('user_id');
    const projectId = sessionStorage.getItem('project_id');
    if (!userId || !projectId) throw new Error('Your session is not ready yet. Reload the app and try again.');

    const controller = new AbortController();
    const outer = options.signal;
    const onOuterAbort = (): void => controller.abort();
    if (outer?.aborted) controller.abort();
    else outer?.addEventListener('abort', onOuterAbort);
    let timedOut = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const armTimer = (): void => {
      clearTimeout(timer);
      timer = setTimeout(() => { timedOut = true; controller.abort(); }, options.idleTimeoutMs ?? ASK_IDLE_TIMEOUT_MS);
    };

    const send = (eventId?: string): Promise<any> => firstValueFrom(this.sendWorkspaceChat({
      template_id: sessionStorage.getItem('template_id') || undefined,
      event_id: eventId ?? null,
      project_id: projectId,
      user_id: userId,
      query,
      workspace_id: options.workspaceId ?? null,
    }));
    const accepted = (response: any): string | undefined => {
      const status = String(response?.status ?? '').toLowerCase();
      if (status && status !== 'success') throw new Error(response?.message || 'The question could not be sent.');
      const id = response?.data?.event_id ?? response?.event_id;
      return id == null || id === '' ? undefined : String(id);
    };

    armTimer();
    try {
      let eventId = options.conversationId
        ? String(options.conversationId)
        : (options.conversation ? this.conversationId(options.conversation) : undefined);
      let stream: Promise<unknown>;
      if (eventId) {
        // A known conversation: listen first, so no frame is published before we are subscribed.
        stream = this.readAnswer(eventId, false, controller.signal, armTimer, options.onFrame);
        stream.catch(() => undefined);
        eventId = accepted(await send(eventId)) ?? eventId;
      } else {
        // A new conversation: the back end names it, then its stream is replayed from the start.
        eventId = accepted(await send());
        if (!eventId) throw new Error('The chat service did not return a conversation id.');
        stream = this.readAnswer(eventId, true, controller.signal, armTimer, options.onFrame);
      }
      // Remembered as soon as the back end names it, so a screen the user
      // left mid-answer still finds its conversation on return.
      if (options.conversation) this.rememberConversation(options.conversation, eventId);
      return { eventId, response: await stream };
    } catch (error) {
      if (timedOut) throw new Error('No answer arrived in time.');
      if (error instanceof HttpErrorResponse) {
        throw new Error(error.error?.detail || error.error?.message || `The question could not be sent (${error.status}).`);
      }
      throw error instanceof Error ? error : new Error('The workflow did not return an answer.');
    } finally {
      clearTimeout(timer);
      outer?.removeEventListener('abort', onOuterAbort);
      controller.abort();
    }
  }

  /**
   * The remembered conversation of that name for the signed-in user, if this
   * browser has one. Kept in localStorage, which every tab of the app shares:
   * sessionStorage is per tab, so the app opened in a new tab (or the browser
   * restarted) showed none of the questions asked before.
   */
  conversationId(name: string): string | undefined {
    try {
      return localStorage.getItem(WorkspaceChatService.conversationKey(name))
        // Remembered by an older version of this service, in this tab only.
        || sessionStorage.getItem(WorkspaceChatService.tabConversationKey(name))
        || undefined;
    } catch {
      return undefined;
    }
  }

  /** Start that name's conversation afresh ("New chat"): the next question opens a new one. */
  forgetConversation(name: string): void {
    try {
      localStorage.removeItem(WorkspaceChatService.conversationKey(name));
      sessionStorage.removeItem(WorkspaceChatService.tabConversationKey(name));
    } catch {
      // Storage is unavailable: there was nothing remembered.
    }
  }

  /**
   * The questions and answers of that name's conversation, oldest first; an
   * empty list when there is none yet. Call it when the screen opens, so what
   * the user asked before is shown again.
   */
  async conversationHistory(name: string, limit = 100): Promise<WorkflowTurn[]> {
    const eventId = this.conversationId(name);
    if (!eventId) return [];
    let entries: EventChatEntry[];
    try {
      const response = await firstValueFrom(this.listEventChats(eventId, limit, 0));
      entries = Array.isArray(response?.data) ? response.data : [];
    } catch (error) {
      // The conversation is gone (deleted, or another account): start a new one.
      if (error instanceof HttpErrorResponse && (error.status === 404 || error.status === 403)) {
        this.forgetConversation(name);
        return [];
      }
      throw new Error(
        error instanceof HttpErrorResponse
          ? error.error?.detail || error.error?.message || `The earlier questions could not be loaded (${error.status}).`
          : 'The earlier questions could not be loaded.',
      );
    }
    // The API lists each turn twice with one id: the question, then the answer.
    const turns = new Map<number, WorkflowTurn>();
    for (const entry of entries) {
      const turn = turns.get(entry.id) ?? { question: '', response: null, askedAt: entry.timestamp };
      if (entry.is_system) {
        turn.response = WorkspaceChatService.storedAnswer(entry.message);
      } else {
        turn.question = typeof entry.message === 'string' ? entry.message : String(entry.message ?? '');
      }
      turns.set(entry.id, turn);
    }
    return [...turns.entries()].sort((a, b) => a[0] - b[0]).map(([, turn]) => turn).filter((turn) => turn.question);
  }

  private rememberConversation(name: string, eventId: string): void {
    try {
      localStorage.setItem(WorkspaceChatService.conversationKey(name), eventId);
    } catch {
      // Storage is unavailable: the conversation still works until the page is left.
    }
  }

  /**
   * Per workflow and per signed-in user: someone else signing in on the same
   * browser never opens this user's conversation (the back end refuses it
   * anyway, and the screen then starts a new one).
   */
  private static conversationKey(name: string): string {
    const templateId = sessionStorage.getItem('template_id') ?? '';
    const userId = sessionStorage.getItem('user_id') ?? '';
    return `aos.conversation.${templateId}.${userId}.${name}`;
  }

  /** Where older versions of this service kept it: this tab only. */
  private static tabConversationKey(name: string): string {
    return `aos.conversation.${sessionStorage.getItem('template_id') ?? ''}.${name}`;
  }

  /** A stored answer as the renderer takes it (the API may hand it over as JSON text). */
  private static storedAnswer(message: unknown): unknown {
    if (typeof message !== 'string') return message ?? null;
    try {
      return JSON.parse(message);
    } catch {
      return message;
    }
  }

  /** Session headers for a stream opened with fetch (the interceptor only covers HttpClient). */
  streamHeaders(): Record<string, string> {
    const headers: Record<string, string> = { Accept: 'text/event-stream', 'Cache-Control': 'no-cache' };
    const loginToken = sessionStorage.getItem('loginToken');
    const csrfToken = sessionStorage.getItem('csrfToken');
    if (loginToken) {
      headers['login-token'] = loginToken;
      headers['Authorization'] = `Bearer ${loginToken}`;
    }
    if (csrfToken) headers['x-csrf-token'] = csrfToken;
    return headers;
  }

  /** Reads one conversation's stream until its "done" frame; resolves with that frame's response. */
  private async readAnswer(
    eventId: string,
    replay: boolean,
    signal: AbortSignal,
    onActivity: () => void,
    onFrame?: (type: string, data: Record<string, unknown>) => void,
  ): Promise<unknown> {
    const url = this.getWorkspaceSseUrl(eventId) + (replay ? '&replay=true' : '');
    const response = await fetch(url, { method: 'GET', headers: this.streamHeaders(), credentials: 'include', signal });
    if (response.status === 401) throw new Error('Your session has expired. Sign in again.');
    if (!response.ok || !response.body) throw new Error(`The answer could not be streamed (${response.status}).`);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) throw new Error('The answer stream ended before the workflow returned an answer.');
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? '';
      for (const block of blocks) {
        const type = /^event:\s*(.+)$/m.exec(block)?.[1]?.trim();
        if (!type) continue;
        onActivity();
        const data = WorkspaceChatService.frameData(block);
        if (type === 'done') {
          const answer = (data['response'] ?? data) as Record<string, unknown> | string | null;
          const failure = WorkspaceChatService.failureText(answer);
          if (failure) throw new Error(failure);
          return answer;
        }
        if (type === 'error') {
          throw new Error(
            WorkspaceChatService.failureText(data) || String(data['message'] ?? data['detail'] ?? 'The workflow run failed.'),
          );
        }
        onFrame?.(type, data);
      }
    }
  }

  /** The JSON payload of one SSE block; `data:` may span several lines. */
  private static frameData(block: string): Record<string, unknown> {
    const lines = block.split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).replace(/^ /, ''));
    try {
      const parsed = JSON.parse(lines.join('\n'));
      return parsed && typeof parsed === 'object' ? parsed as Record<string, unknown> : {};
    } catch {
      return {};
    }
  }

  /** A run can fail and still end on "done", carrying { error } or { status: 'failed' }. */
  private static failureText(source: unknown): string {
    if (!source || typeof source !== 'object') return '';
    const record = source as Record<string, unknown>;
    if (typeof record['error'] === 'string' && record['error']) return record['error'];
    if (record['status'] === 'error' || record['status'] === 'failed') {
      return typeof record['message'] === 'string' && record['message'] ? record['message'] : 'The workflow run failed.';
    }
    return '';
  }
}
