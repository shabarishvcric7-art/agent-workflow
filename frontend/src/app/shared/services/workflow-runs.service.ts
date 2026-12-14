import { Injectable } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import { EnvironmentConfig } from '../../config';

export type RunStatus = 'PENDING' | 'IN_PROGRESS' | 'AWAITING_HIL' | 'COMPLETED' | 'FAILED' | 'SKIPPED';

/** One workflow run (scheduled or submitted) as Run History lists it. */
export interface WorkflowRun {
  ticket_id: string;
  title?: string | null;
  description?: string | null;
  status: RunStatus;
  trigger?: 'manual' | 'schedule' | null;
  scheduled_for?: string | null;
  submitted_at?: string | null;
  updated_at?: string | null;
  result?: unknown;
  error?: string | null;
  /** Plan step id → the engine's latest report for it; sent on each stream frame and with the flow. */
  node_states?: Record<string, NodeState>;
}

export interface NodeState {
  state: 'running' | 'completed' | 'failed';
  /** The event's time as the engine sent it (epoch seconds or ms), if any. */
  at?: string | number | null;
}

export interface HilRequest {
  hil_id: string;
  node_id: string;
  description: string;
  options: { label: string; value: string }[];
}

export interface WorkflowRunStatus extends WorkflowRun {
  hil_request?: HilRequest | null;
}

/** The run schedule as the app holds it. */
export interface ScheduleDefinition {
  start_at: string;
  timezone: string;
  repeat: 'once' | 'minutes' | 'hours' | 'daily' | 'weekly' | 'monthly';
  /** Every N minutes (1-59) or hours (1-24), counted from start_at. */
  interval?: number | null;
  /** Weekly: the days. Every N: optional, the days it runs on. 0 = Monday. */
  weekly_days?: number[] | null;
  /** Every N only: runs for this many hours from the start time each day. */
  window_hours?: number | null;
  monthly_day?: number | 'last' | null;
  end_date?: string | null;
  ticket_title: string;
  ticket_description?: string | null;
}

export interface AppSchedule {
  schedule: ScheduleDefinition | null;
  next_run_at: string | null;
  /** True while the schedule is paused; the schedule is kept. */
  paused?: boolean;
}

/** A step of the workflow's plan, as exported with the app. */
export interface PlanStep {
  id: string;
  title: string;
  description?: string | null;
  agent?: string | null;
  /** Set when this node re-runs another step rather than doing work itself. */
  retry_of?: string | null;
}

/** A link between two plan nodes, with the condition it is followed on. */
export interface PlanEdge {
  from: string;
  to: string;
  /** The plan's condition, drawn on the branch: "Step 1 failed, retry". */
  label?: string | null;
}

export interface RunFlow {
  steps: PlanStep[];
  edges?: PlanEdge[];
  node_states?: Record<string, NodeState>;
}

@Injectable({ providedIn: 'root' })
export class WorkflowRunsService {
  // Same base the csrf interceptor matches on, so these calls are authenticated.
  private readonly base = `${EnvironmentConfig.AGENTOS_API}/workflows`;

  constructor(private readonly http: HttpClient) {}

  listRuns(
    filters: {
      search?: string;
      status?: string;
      trigger?: string;
      date_from?: string;
      date_to?: string;
      /** Minutes east of UTC; the date bounds are days in this zone. */
      tz_offset?: string;
    } = {}
  ): Observable<{ runs: WorkflowRun[] }> {
    let params = new HttpParams();
    for (const [key, value] of Object.entries(filters)) {
      if (value) params = params.set(key, value);
    }
    return this.http.get<{ runs: WorkflowRun[] }>(`${this.base}/runs`, { params });
  }

  getStatus(ticketId: string): Observable<WorkflowRunStatus> {
    return this.http.get<WorkflowRunStatus>(`${this.base}/${encodeURIComponent(ticketId)}/status`);
  }

  getSchedule(): Observable<AppSchedule> {
    return this.http.get<AppSchedule>(`${this.base}/schedule`);
  }

  respondHil(ticketId: string, action: string, feedback?: string): Observable<unknown> {
    return this.http.post(`${this.base}/${encodeURIComponent(ticketId)}/hil/respond`, { action, feedback });
  }

  /** SSE feed of this app's run changes (see RunHistoryComponent.openRunStream). */
  get streamUrl(): string {
    return `${this.base}/stream`;
  }

  getFlow(ticketId: string): Observable<RunFlow> {
    return this.http.get<RunFlow>(`${this.base}/runs/${encodeURIComponent(ticketId)}/flow`);
  }

  openRunChat(ticketId: string): Observable<{ event_id: number }> {
    return this.http.post<{ event_id: number }>(`${this.base}/runs/${encodeURIComponent(ticketId)}/chat`, {});
  }
}
