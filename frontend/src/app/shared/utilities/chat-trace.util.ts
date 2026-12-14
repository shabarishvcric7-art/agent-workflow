import { AgentLane, TodoItem, ToolCallEntry } from '../../workspace/chat-trace.types';
import { TraceFrame } from '../services/workspace-chat.service';
import { ChatUsage, parseChatUsage } from './chat-usage.util';

/** The fields a stored trace contributes to an assistant message. */
export interface ParsedTrace {
  thinkingText?: string;
  todos?: TodoItem[];
  toolCalls?: ToolCallEntry[];
  lanes?: AgentLane[];
  usage?: ChatUsage;
}

/** The supervisor's node name; its frames stay on the main trace. */
export const SUPERVISOR_NODE = 'supervisor';

/**
 * The agent lane a frame belongs to, or `undefined` for the main trace: frames
 * without a `node` (single-agent runs, older backends) and the supervisor's own.
 */
export function laneNodeOf(data: Record<string, unknown> | undefined): string | undefined {
  const node = data?.['node'];
  return typeof node === 'string' && node && node !== SUPERVISOR_NODE ? node : undefined;
}

/**
 * Fold one lane-tagged frame into the lanes. Pure: returns a new array. The
 * lane that receives a frame is `running`; every other lane that was running
 * is settled `done`, since the supervisor moved on (parallel runs keep each
 * lane running until the turn ends, because their frames interleave).
 */
export function applyLaneFrame(
  lanes: AgentLane[],
  event: string,
  data: Record<string, unknown>,
  nextToolId: () => string,
  parallel = false,
): AgentLane[] {
  const node = laneNodeOf(data);
  if (!node) {
    return lanes;
  }
  const label = typeof data['node_label'] === 'string' && data['node_label'] ? data['node_label'] : node;
  const existing = lanes.find((lane) => lane.node === node);
  let lane: AgentLane = existing
    ? { ...existing, status: 'running' }
    : { node, label, status: 'running', thinkingText: '', toolCalls: [], text: '' };

  if (event === 'thinking' && typeof data['text'] === 'string') {
    lane = { ...lane, thinkingText: lane.thinkingText + data['text'] };
  } else if (event === 'token' && typeof data['token'] === 'string') {
    lane = { ...lane, text: lane.text + data['token'] };
  } else if (event === 'todo' && Array.isArray(data['todos'])) {
    lane = { ...lane, todos: data['todos'] as TodoItem[] };
  } else if (event === 'tool_start' && typeof data['tool'] === 'string') {
    lane = { ...lane, toolCalls: [...lane.toolCalls, { id: nextToolId(), tool: data['tool'], status: 'running' }] };
  } else if (event === 'tool_end') {
    lane = { ...lane, toolCalls: settleToolCall(lane.toolCalls, typeof data['tool'] === 'string' ? data['tool'] : undefined) };
  } else {
    return lanes;
  }

  const updated = existing ? lanes.map((other) => (other.node === node ? lane : other)) : [...lanes, lane];
  if (parallel) {
    return updated;
  }
  return updated.map((other) => (
    other.node !== node && other.status === 'running' ? { ...other, status: 'done' as const } : other
  ));
}

/** Settle every lane (and its tools) once the turn is over. */
export function settleAllLanes(lanes: AgentLane[]): AgentLane[] {
  return lanes.map((lane) => ({ ...lane, status: 'done', toolCalls: settleAllToolCalls(lane.toolCalls) }));
}

/**
 * Mark the matching running tool `done`. Prefers the last running call with a
 * matching name; falls back to the last running one when `tool` is absent.
 */
export function settleToolCall(calls: ToolCallEntry[], tool?: string): ToolCallEntry[] {
  let targetIndex = -1;
  for (let i = calls.length - 1; i >= 0; i--) {
    if (calls[i].status !== 'running') {
      continue;
    }
    if (!tool || calls[i].tool === tool) {
      targetIndex = i;
      break;
    }
  }
  if (targetIndex === -1) {
    return calls;
  }
  return calls.map((call, i) => (i === targetIndex ? { ...call, status: 'done' } : call));
}

/** Force every still-running tool to `done` (finalize / error / stream close). */
export function settleAllToolCalls(calls: ToolCallEntry[]): ToolCallEntry[] {
  return calls.map((call) => (call.status === 'running' ? { ...call, status: 'done' } : call));
}

/**
 * Reduce a persisted trace (frames from the list-chats API) into message
 * fields, mirroring the live handlers: thinking concatenates, the last todo
 * frame wins, tool_start frames become static chips, the last usage frame is
 * the turn's total.
 */
export function parseTraceFrames(trace?: TraceFrame[] | null, idPrefix = 'htool'): ParsedTrace | null {
  if (!Array.isArray(trace) || !trace.length) {
    return null;
  }

  let thinkingText = '';
  let todos: TodoItem[] | undefined;
  let toolCalls: ToolCallEntry[] = [];
  let lanes: AgentLane[] = [];
  let usage: ChatUsage | undefined;
  let toolSeq = 0;
  const nextToolId = (): string => `${idPrefix}-${toolSeq++}`;

  for (const frame of trace) {
    const data = frame?.data ?? {};
    // An agent lane's frames (node tag, see WORKFLOW-CHAT-STREAM-LANES) go to
    // that lane; the supervisor's and untagged frames stay on the main trace.
    if (laneNodeOf(data as Record<string, unknown>)) {
      lanes = applyLaneFrame(lanes, String(frame?.event), data as Record<string, unknown>, nextToolId, true);
      continue;
    }
    if (frame?.event === 'thinking' && typeof data.text === 'string') {
      thinkingText += data.text;
    } else if (frame?.event === 'todo' && Array.isArray(data.todos)) {
      todos = data.todos;
    } else if (frame?.event === 'tool_start' && typeof data.tool === 'string') {
      toolCalls = [...toolCalls, { id: `${idPrefix}-${toolSeq++}`, tool: data.tool, status: 'running' }];
    } else if (frame?.event === 'tool_end') {
      toolCalls = settleToolCall(toolCalls, typeof data.tool === 'string' ? data.tool : undefined);
    } else if (frame?.event === 'usage') {
      usage = parseChatUsage(data.usage) ?? usage;
    }
  }

  // A persisted turn is complete — any tool without an end frame is done.
  toolCalls = settleAllToolCalls(toolCalls);
  lanes = settleAllLanes(lanes);

  if (!thinkingText && !todos && !toolCalls.length && !lanes.length && !usage) {
    return null;
  }
  return {
    thinkingText: thinkingText || undefined,
    todos,
    toolCalls: toolCalls.length ? toolCalls : undefined,
    lanes: lanes.length ? lanes : undefined,
    usage,
  };
}
