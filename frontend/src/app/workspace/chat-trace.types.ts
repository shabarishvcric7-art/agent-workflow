/** Shared model for an agent run's live trace (plan checklist + tool calls). */

export interface TodoItem {
  content: string;
  status: 'pending' | 'in_progress' | 'completed' | string;
}

export interface ToolCallEntry {
  /** Stable id so a tool_end frame can settle the matching tool_start. */
  id: string;
  tool: string;
  status: 'running' | 'done';
}

/**
 * One agent's lane in a multi-agent (supervisor) run. Frames tagged with a
 * `node` other than `supervisor` land here instead of on the main trace, so
 * each agent's thinking, plan, tools and streamed text show under its own
 * name rather than interleaved with the supervisor's.
 */
export interface AgentLane {
  /** Graph node name (the `node` field on the frame). */
  node: string;
  /** Display name (`node_label` on the frame, falling back to `node`). */
  label: string;
  /** `running` while frames arrive; `done` once another lane or the turn ends. */
  status: 'running' | 'done';
  thinkingText: string;
  todos?: TodoItem[];
  toolCalls: ToolCallEntry[];
  /** The agent's streamed reply text (its own work, not the final answer). */
  text: string;
}
