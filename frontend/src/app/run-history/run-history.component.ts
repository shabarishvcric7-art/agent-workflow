import {
  ChangeDetectorRef,
  Component,
  ElementRef,
  Injector,
  NgZone,
  OnDestroy,
  OnInit,
  ViewChild,
  afterNextRender
} from '@angular/core';
import { DatePipe } from '@angular/common';
import { EMPTY, Subject, Subscription, forkJoin, of } from 'rxjs';
import { catchError, debounceTime, startWith, switchMap } from 'rxjs/operators';
import { HeaderComponent } from '../shared/components/header/header.component';
import { AoButtonComponent } from '../shared/ui/button/button.component';
import { AoChatShellComponent } from '../shared/ui/chat-shell/chat-shell.component';
import { AoChipComponent, AoChipTone } from '../shared/ui/chip/chip.component';
import { AoDatePickerComponent } from '../shared/ui/date-picker/date-picker.component';
import { AoEmptyStateComponent } from '../shared/ui/empty-state/empty-state.component';
import { AoIconButtonComponent } from '../shared/ui/icon-button/icon-button.component';
import { AoIconComponent } from '../shared/ui/icon/icon.component';
import { AoSearchInputComponent } from '../shared/ui/search-input/search-input.component';
import { ChatResponseRendererComponent } from '../workspace/chat-response-renderer/chat-response-renderer.component';
import { EventChatEntry, WorkspaceChatService } from '../shared/services/workspace-chat.service';
import {
  AppSchedule,
  NodeState,
  PlanEdge,
  PlanStep,
  RunFlow,
  RunStatus,
  WorkflowRun,
  WorkflowRunStatus,
  WorkflowRunsService
} from '../shared/services/workflow-runs.service';
import { ChatThinkingTodosComponent } from '../workspace/chat-thinking-todos/chat-thinking-todos.component';
import { TodoItem, ToolCallEntry } from '../workspace/chat-trace.types';
import { ChatUsage, formatChatUsage, parseChatUsage } from '../shared/utilities/chat-usage.util';
import { parseTraceFrames, settleAllToolCalls, settleToolCall } from '../shared/utilities/chat-trace.util';

interface FlowStep {
  label: string;
  state: 'done' | 'active' | 'failed' | 'waiting';
  /** A run field is an ISO string; a step's own time comes from its event. */
  at?: string | Date | null;
  detail?: string | null;
  /** The engine reports this node running now (shows the node's progress bar). */
  running?: boolean;
  /**
   * Nodes that re-run this step, drawn beside the sequence rather than in it,
   * the way the platform's Orchestration view draws them.
   */
  branch?: BranchStep[];
  /** The condition on the edge that carries the run on to the next step. */
  nextLabel?: string | null;
}

/** A retry node and the two edges that take the run out to it and back. */
interface BranchStep extends FlowStep {
  /** The condition on the edge into the retry, e.g. "Step 1 failed". */
  intoLabel?: string | null;
  /** The condition on the edge back to the sequence. */
  outLabel?: string | null;
}

/** A node placed on the canvas: a box at a point, with its size. */
interface GraphNode {
  step: FlowStep;
  x: number;
  y: number;
  retry: boolean;
}

/** A connector: the elbow path to stroke, and where its label sits on it. */
interface GraphEdge {
  d: string;
  label?: string | null;
  labelX: number;
  labelY: number;
}

/** Everything the canvas draws, already positioned. */
interface Graph {
  nodes: GraphNode[];
  edges: GraphEdge[];
  width: number;
  height: number;
}

//: Canvas geometry. Fixed rather than measured, so the connectors can be
//: drawn without waiting for a layout pass and never disagree with the boxes.
const NODE_W = 240;
const NODE_H = 96;
const ROW_GAP = 72;
const COL_GAP = 96;
//: Space kept to the left of the sequence for the edge that carries a step's
//: success past its retry's return path, so the two never lie on each other.
const LEFT_LANE = 72;
const PAD = 28;
/** The fit never shrinks the graph below this: boxes stay readable, a long run is panned. */
const FIT_MIN_SCALE = 0.85;
/** Breathing room the fit leaves around the graph. */
const FIT_MARGIN = 16;

/** One chat turn, in the shape the workspace thread renders. */
interface ChatLine {
  id: number;
  author: 'user' | 'assistant';
  text: string;
  response: Record<string, unknown> | null;
  /** Agent run trace: reasoning text, plan checklist, tools used. */
  thinkingText?: string;
  todos?: TodoItem[];
  toolCalls?: ToolCallEntry[];
  usage?: ChatUsage;
  /** The answer is still on its way: keeps the thinking card open. */
  streaming?: boolean;
  isError?: boolean;
  timestamp: Date;
}

/** Keys that mark a stored answer as a renderable response envelope. */
const RESPONSE_PART_KEYS = ['text_response', 'chart_response', 'graph_response', 'diagram_response', 'image_response'];

const TERMINAL: RunStatus[] = ['COMPLETED', 'FAILED', 'SKIPPED'];
const NODE_STEP_STATE: Record<NodeState['state'], FlowStep['state']> = { running: 'active', completed: 'done', failed: 'failed' };
/** Reconnect backoff for the run stream: 2 s doubling to 30 s. */
const STREAM_RETRY_MIN_MS = 2000;
const STREAM_RETRY_MAX_MS = 30000;
const CHAT_TIMEOUT_MS = 180000;
/** Side column widths (px): default and the range the user can drag within. */
const COLUMN_WIDTHS = { runs: { initial: 360, min: 280, max: 600 }, chat: { initial: 360, min: 300, max: 640 } };
/** The Solution Graph keeps at least this much when a side column is dragged. */
const MIN_GRAPH_WIDTH = 280;
const WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];

/** The status tone of a run's chip, one per run state. */
const STATUS_TONE: Record<RunStatus, AoChipTone> = {
  PENDING: 'neutral',
  IN_PROGRESS: 'warning',
  AWAITING_HIL: 'info',
  COMPLETED: 'success',
  FAILED: 'danger',
  SKIPPED: 'neutral'
};

/**
 * Run History: the landing screen of a runtime (workflow) app. Lists the app's
 * runs, shows how the selected one progressed, and lets the user chat about it.
 */
@Component({
  selector: 'app-run-history',
  standalone: true,
  imports: [
    HeaderComponent,
    DatePipe,
    AoButtonComponent,
    AoChatShellComponent,
    AoChipComponent,
    AoDatePickerComponent,
    AoEmptyStateComponent,
    AoIconButtonComponent,
    AoIconComponent,
    AoSearchInputComponent,
    ChatResponseRendererComponent,
    ChatThinkingTodosComponent
  ],
  templateUrl: './run-history.component.html',
  styleUrls: ['./run-history.component.scss']
})
export class RunHistoryComponent implements OnInit, OnDestroy {
  public readonly statusOptions: { value: string; label: string }[] = [
    { value: '', label: 'All' },
    { value: 'PENDING', label: 'Queued' },
    { value: 'IN_PROGRESS', label: 'In progress' },
    { value: 'AWAITING_HIL', label: 'Needs approval' },
    { value: 'COMPLETED', label: 'Completed' },
    { value: 'FAILED', label: 'Failed' },
    { value: 'SKIPPED', label: 'Skipped' }
  ];
  public schedule: AppSchedule | null = null;

  public runs: WorkflowRun[] = [];
  public search = '';
  public statusFilter = '';
  public scheduledOnly = false;
  /** yyyy-MM-dd bounds on when a run was submitted; empty means unbounded. */
  public dateFrom = '';
  public dateTo = '';

  public isLoadingRuns = true;
  public listError = '';

  public selected: WorkflowRunStatus | null = null;
  public runsWidth = COLUMN_WIDTHS.runs.initial;
  public chatWidth = COLUMN_WIDTHS.chat.initial;
  public readonly columnWidths = COLUMN_WIDTHS;
  /** Solution Graph zoom, same range as the platform's flow canvas. */
  public graphScale = 1;
  /** Where the graph layer sits in the viewport, in viewport pixels. */
  public panX = 0;
  public panY = 0;
  public isPanning = false;
  public steps: FlowStep[] = [];
  public graph: Graph = { nodes: [], edges: [], width: 0, height: 0 };
  public readonly nodeWidth = NODE_W;
  public readonly nodeHeight = NODE_H;
  private planSteps: PlanStep[] = [];
  private planEdges: PlanEdge[] = [];


  public chatLines: ChatLine[] = [];
  public question = '';
  public isAsking = false;
  public chatError = '';
  private chatEventId: number | null = null;

  /** The shell owns the thread's scrolling; this is only used to land on the newest message of a freshly opened run. */
  @ViewChild(AoChatShellComponent)
  private readonly chatShell?: AoChatShellComponent;

  /** The graph's viewport and the layer it moves; both exist only while a run is selected. */
  @ViewChild('graphViewport') private graphViewport?: ElementRef<HTMLDivElement>;
  @ViewChild('graphLayer') private graphLayer?: ElementRef<HTMLDivElement>;
  @ViewChild('graphCanvas') private graphCanvas?: ElementRef<HTMLDivElement>;
  /** The run the canvas is laid out for; a different one starts from a fitted view. */
  private graphRunId?: string;
  /** The running node already panned into view, so the user's own panning is not fought. */
  private revealedNode?: string;
  /**
   * The view is still the automatic fit: the first fit runs before the columns
   * settle, so it is redone as the viewport resizes, until the user pans or zooms.
   */
  private fitted = false;
  private viewportObserver?: ResizeObserver;
  private observedViewport?: HTMLElement;
  /**
   * Ends the drag in flight — a column resize or a graph pan. Both listen on
   * the document until the pointer is released, so leaving the screen
   * mid-drag would leave those listeners behind.
   */
  private endDrag?: () => void;

  /** The assistant line the current turn streams into; null until its first trace frame. */
  public streamingLineId: number | null = null;
  private streamingThinking = '';
  private streamingTodos?: TodoItem[];
  private streamingToolCalls: ToolCallEntry[] = [];
  private streamingUsage: ChatUsage | null = null;
  private toolSeq = 0;
  /** Bumped by every ask and stop, so a turn that ended late cannot touch the next one. */
  private askTurn = 0;
  private replyTimer?: ReturnType<typeof setTimeout>;

  private readonly filters$ = new Subject<void>();
  private readonly subs = new Subscription();
  private statusSub?: Subscription;
  private streamAbort?: AbortController;
  private runStream?: AbortController;
  private streamRetryMs = STREAM_RETRY_MIN_MS;
  private streamRetryTimer?: ReturnType<typeof setTimeout>;
  /** Every run this screen has listed, so a list reload can tell a new run from an old one. */
  private readonly seenTickets = new Set<string>();
  /** Set by a stream (re)connect: the reload it triggers selects a run that started meanwhile. */
  private selectNewestOnLoad = false;
  private destroyed = false;

  constructor(
    private readonly runsService: WorkflowRunsService,
    private readonly chatService: WorkspaceChatService,
    private readonly zone: NgZone,
    private readonly cdr: ChangeDetectorRef,
    private readonly injector: Injector
  ) {}

  public ngOnInit(): void {
    this.loadSchedule();
    // The list loads on open, when filters change and when the stream
    // reconnects; everything else arrives as pushed run updates.
    this.subs.add(
      this.filters$.pipe(
        debounceTime(250),
        startWith(undefined),
        switchMap(() => this.runsService.listRuns({
          search: this.search,
          status: this.statusFilter,
          trigger: this.scheduledOnly ? 'schedule' : '',
          date_from: this.dateFrom,
          date_to: this.dateTo,
          tz_offset: this.dateFrom || this.dateTo ? String(RunHistoryComponent.tzOffsetMinutes()) : ''
        }).pipe(catchError(() => {
          this.isLoadingRuns = false;
          this.listError = 'Runs could not be loaded.';
          return EMPTY;
        })))
      ).subscribe(({ runs }) => {
        this.runs = runs;
        this.isLoadingRuns = false;
        this.listError = '';
        // A run that started while the stream was down shows up only here.
        const firstLoad = !this.seenTickets.size;
        const newest = runs[0];
        const newestUnseen = !!newest && !this.seenTickets.has(newest.ticket_id);
        runs.forEach((run) => this.seenTickets.add(run.ticket_id));
        if (!this.selected && runs.length) {
          this.select(runs[0]);
        } else if (this.selectNewestOnLoad && !firstLoad && newestUnseen) {
          this.select(newest);
        }
        this.selectNewestOnLoad = false;
      })
    );
    this.openRunStream();
  }

  private loadSchedule(): void {
    this.runsService.getSchedule().subscribe({
      next: (schedule) => (this.schedule = schedule?.schedule ? schedule : null),
      error: () => (this.schedule = null)
    });
  }

  public ngOnDestroy(): void {
    this.destroyed = true;
    this.endDrag?.();
    this.subs.unsubscribe();
    this.statusSub?.unsubscribe();
    this.streamAbort?.abort();
    this.viewportObserver?.disconnect();
    this.runStream?.abort();
    clearTimeout(this.streamRetryTimer);
    clearTimeout(this.replyTimer);
  }

  /** True when anything is narrowing the list, so the control can be offered. */
  public get hasFilters(): boolean {
    return !!(this.search || this.statusFilter || this.scheduledOnly || this.dateFrom || this.dateTo);
  }

  /** Back to every run: the search, the chips and both dates together. */
  public clearFilters(): void {
    if (!this.hasFilters) return;
    this.search = '';
    this.statusFilter = '';
    this.scheduledOnly = false;
    this.dateFrom = '';
    this.dateTo = '';
    this.onFiltersChanged();
  }

  public onFiltersChanged(): void {
    this.filters$.next();
  }

  public onSearchChange(text: string): void {
    const next = text ?? '';
    // The same text again is not a new search; a reload would only cancel the one in flight.
    if (next === this.search) return;
    this.search = next;
    this.onFiltersChanged();
  }

  /** Single-choice status filter; pressing the chosen one again goes back to every status. */
  public onStatusChip(value: string): void {
    const next = this.statusFilter === value ? '' : value;
    if (next === this.statusFilter) return;
    this.statusFilter = next;
    this.onFiltersChanged();
  }

  /** "Scheduled only" is a toggle of its own, beside the status choice. */
  public toggleScheduledOnly(): void {
    this.scheduledOnly = !this.scheduledOnly;
    this.onFiltersChanged();
  }

  public onDateChange(which: 'from' | 'to', date: string | null): void {
    const value = date ?? '';
    if (which === 'from') {
      this.dateFrom = value;
    } else {
      this.dateTo = value;
    }
    this.onFiltersChanged();
  }

  public get schedulePaused(): boolean {
    return !!this.schedule?.paused;
  }

  /**
   * Drags a side column's inner edge; the Solution Graph takes what is left.
   *
   * The drag paints the grid directly, outside Angular and once per frame: a
   * pointer moves far more often than a frame is drawn, and each move used to
   * run change detection over all three columns, which is what made the
   * handle stutter. The width is committed to the component once, on release.
   */
  public startResize(column: 'runs' | 'chat', event: PointerEvent): void {
    event.preventDefault();
    const handle = event.currentTarget as HTMLElement;
    const grid = handle.closest('.rh') as HTMLElement | null;
    const startX = event.clientX;
    const startWidth = column === 'runs' ? this.runsWidth : this.chatWidth;
    // Runs grows to the right, the chat to the left.
    const direction = column === 'runs' ? 1 : -1;
    const gridWidth = grid?.clientWidth ?? 0;
    let latest = startWidth;
    let frame = 0;
    const paint = (): void => {
      frame = 0;
      const runs = column === 'runs' ? latest : this.runsWidth;
      const chat = column === 'chat' ? latest : this.chatWidth;
      grid?.style.setProperty('--rh-runs-width', `${runs}px`);
      grid?.style.setProperty('--rh-chat-width', `${chat}px`);
    };
    const move = (e: PointerEvent): void => {
      latest = this.clampColumnWidth(column, startWidth + (e.clientX - startX) * direction, gridWidth);
      if (!frame) frame = requestAnimationFrame(paint);
    };
    const stop = (): void => {
      this.endDrag = undefined;
      document.removeEventListener('pointermove', move);
      document.removeEventListener('pointerup', stop);
      document.removeEventListener('pointercancel', stop);
      cancelAnimationFrame(frame);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
      if (handle.hasPointerCapture?.(event.pointerId)) handle.releasePointerCapture(event.pointerId);
      if (this.destroyed) return;
      // Back inside Angular for the one change detection the drag needs.
      this.zone.run(() => this.setColumnWidth(column, latest, gridWidth));
    };
    // Any drag still in flight ends before this one starts.
    this.endDrag?.();
    this.endDrag = stop;
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';
    // The handle keeps the pointer, so a fast drag past it still follows.
    handle.setPointerCapture?.(event.pointerId);
    this.zone.runOutsideAngular(() => {
      document.addEventListener('pointermove', move);
      document.addEventListener('pointerup', stop);
      document.addEventListener('pointercancel', stop);
    });
  }

  public resizeByKey(column: 'runs' | 'chat', event: KeyboardEvent): void {
    const step = { ArrowLeft: -16, ArrowRight: 16 }[event.key];
    if (!step) return;
    event.preventDefault();
    const width = column === 'runs' ? this.runsWidth : this.chatWidth;
    const gridWidth = (event.target as HTMLElement).closest('.rh')?.clientWidth ?? 0;
    this.setColumnWidth(column, width + (column === 'runs' ? step : -step), gridWidth);
  }

  /** Clamps to the column's range and, when the grid width is known, leaves the graph its minimum. */
  private clampColumnWidth(column: 'runs' | 'chat', width: number, gridWidth = 0): number {
    const { min } = COLUMN_WIDTHS[column];
    const other = column === 'runs' ? this.chatWidth : this.runsWidth;
    const max = gridWidth
      ? Math.min(COLUMN_WIDTHS[column].max, gridWidth - other - MIN_GRAPH_WIDTH)
      : COLUMN_WIDTHS[column].max;
    return Math.round(Math.min(Math.max(max, min), Math.max(min, width)));
  }

  private setColumnWidth(column: 'runs' | 'chat', width: number, gridWidth = 0): void {
    const clamped = this.clampColumnWidth(column, width, gridWidth);
    if (column === 'runs') this.runsWidth = clamped; else this.chatWidth = clamped;
  }

  /** The graph layer's placement: pan then scale, about the layer's own origin. */
  public get graphTransform(): string {
    return `translate(${this.panX}px, ${this.panY}px) scale(${this.graphScale})`;
  }

  /** Zooms about the middle of the viewport, so what is in view stays in view. */
  public zoomGraph(factor: number): void {
    this.fitted = false;
    const next = Math.min(3, Math.max(0.2, this.graphScale * factor));
    const viewport = this.graphViewport?.nativeElement;
    if (viewport) {
      const cx = viewport.clientWidth / 2;
      const cy = viewport.clientHeight / 2;
      const ratio = next / this.graphScale;
      this.panX = cx - (cx - this.panX) * ratio;
      this.panY = cy - (cy - this.panY) * ratio;
    }
    this.graphScale = next;
  }

  /**
   * The starting view, and Fit: the graph fitted to the viewport's width and
   * centred. The scale never drops below FIT_MIN_SCALE, so a long run is not
   * shrunk to postage stamps; one taller than the viewport starts at its top.
   */
  public fitGraph(): void {
    const viewport = this.graphViewport?.nativeElement;
    const layer = this.graphLayer?.nativeElement;
    if (!viewport || !layer) return;
    const width = layer.offsetWidth || this.graph.width;
    const height = layer.offsetHeight || this.graph.height;
    if (!width || !height) return;
    const byWidth = (viewport.clientWidth - FIT_MARGIN * 2) / width;
    const byHeight = (viewport.clientHeight - FIT_MARGIN * 2) / height;
    this.graphScale = Math.max(FIT_MIN_SCALE, Math.min(1, byWidth, byHeight));
    const scaledHeight = height * this.graphScale;
    this.panX = (viewport.clientWidth - width * this.graphScale) / 2;
    this.panY = scaledHeight <= viewport.clientHeight ? (viewport.clientHeight - scaledHeight) / 2 : FIT_MARGIN;
    this.fitted = true;
  }

  /** Refits on a viewport resize while the view is still the automatic fit; the viewport is new per run shown. */
  private observeViewport(): void {
    const viewport = this.graphViewport?.nativeElement;
    if (!viewport || viewport === this.observedViewport || typeof ResizeObserver === 'undefined') return;
    this.viewportObserver?.disconnect();
    this.observedViewport = viewport;
    this.viewportObserver = new ResizeObserver(() => {
      if (!this.fitted || this.destroyed) return;
      this.zone.run(() => {
        this.fitGraph();
        this.cdr.detectChanges();
      });
    });
    this.viewportObserver.observe(viewport);
  }

  /** The wheel zooms about the pointer, as on the platform's workflow canvas. */
  public onGraphWheel(event: WheelEvent): void {
    const viewport = this.graphViewport?.nativeElement;
    if (!viewport) return;
    event.preventDefault();
    this.fitted = false;
    const rect = viewport.getBoundingClientRect();
    const cx = event.clientX - rect.left;
    const cy = event.clientY - rect.top;
    const next = Math.min(3, Math.max(0.2, this.graphScale * (event.deltaY > 0 ? 0.9 : 1.1)));
    const ratio = next / this.graphScale;
    this.panX = cx - (cx - this.panX) * ratio;
    this.panY = cy - (cy - this.panY) * ratio;
    this.graphScale = next;
  }

  /**
   * Drags the graph around the viewport. Painted directly and once per frame
   * outside Angular, like the column drag, and released back inside it.
   */
  public startPan(event: PointerEvent): void {
    const viewport = this.graphViewport?.nativeElement;
    const layer = this.graphLayer?.nativeElement;
    // A press on a control inside the graph is not a drag.
    if (!viewport || !layer || event.button !== 0 || (event.target as HTMLElement).closest('button, a, input')) return;
    event.preventDefault();
    this.fitted = false;
    const startX = event.clientX - this.panX;
    const startY = event.clientY - this.panY;
    let frame = 0;
    const paint = (): void => {
      frame = 0;
      layer.style.transform = this.graphTransform;
    };
    const move = (e: PointerEvent): void => {
      // Written to the component as it happens: a change detection landing
      // mid-drag (a pushed run update) re-binds the transform from these.
      this.panX = e.clientX - startX;
      this.panY = e.clientY - startY;
      if (!frame) frame = requestAnimationFrame(paint);
    };
    const stop = (): void => {
      this.endDrag = undefined;
      document.removeEventListener('pointermove', move);
      document.removeEventListener('pointerup', stop);
      document.removeEventListener('pointercancel', stop);
      cancelAnimationFrame(frame);
      if (viewport.hasPointerCapture?.(event.pointerId)) viewport.releasePointerCapture(event.pointerId);
      if (this.destroyed) return;
      this.zone.run(() => (this.isPanning = false));
    };
    this.endDrag?.();
    this.endDrag = stop;
    this.isPanning = true;
    viewport.setPointerCapture?.(event.pointerId);
    this.zone.runOutsideAngular(() => {
      document.addEventListener('pointermove', move);
      document.addEventListener('pointerup', stop);
      document.addEventListener('pointercancel', stop);
    });
  }

  public statusTone(status: RunStatus): AoChipTone {
    return STATUS_TONE[status] ?? 'neutral';
  }

  public get scheduleChipText(): string {
    const base = this.schedulePaused ? `Paused · ${this.scheduleText}` : this.scheduleText;
    const next = this.schedule?.next_run_at;
    if (!next || this.schedulePaused) return base;
    const when = new Date(next).toLocaleString(undefined, {
      weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit'
    });
    return `${base} · next ${when}`;
  }

  public get scheduleText(): string {
    const s = this.schedule?.schedule;
    if (!s) return '';
    const time = s.start_at.slice(11, 16);
    const tz = s.timezone;
    const until = s.end_date ? ` until ${s.end_date}` : '';
    switch (s.repeat) {
      case 'once': return `Once on ${s.start_at.slice(0, 10)} at ${time} ${tz}`;
      case 'minutes':
      case 'hours': {
        const unit = s.repeat === 'minutes' ? 'minute' : 'hour';
        const every = s.interval === 1 ? `Every ${unit}` : `Every ${s.interval} ${unit}s`;
        const days = s.weekly_days?.length ? ` on ${s.weekly_days.map((d) => WEEKDAYS[d]).join(', ')}` : '';
        if (s.window_hours) {
          const hours = s.window_hours === 1 ? '1 hour' : `${s.window_hours} hours`;
          return `${every} for ${hours} from ${time} ${tz}${days}${until}`;
        }
        return `${every} from ${s.start_at.slice(0, 10)} ${time} ${tz}${days}${until}`;
      }
      case 'daily': return `Daily at ${time} ${tz}${until}`;
      case 'weekly': return `${(s.weekly_days ?? []).map((d) => WEEKDAYS[d]).join(', ')} at ${time} ${tz}${until}`;
      default: return `Monthly on ${s.monthly_day === 'last' ? 'the last day' : `day ${s.monthly_day}`} at ${time} ${tz}${until}`;
    }
  }

  public statusLabel(status: RunStatus): string {
    return {
      PENDING: 'Queued',
      IN_PROGRESS: 'In progress',
      AWAITING_HIL: 'Needs approval',
      COMPLETED: 'Completed',
      FAILED: 'Failed',
      SKIPPED: 'Skipped'
    }[status] ?? status;
  }

  public select(run: WorkflowRun): void {
    if (this.selected?.ticket_id === run.ticket_id) return;
    this.selected = { ...run };
    this.planSteps = [];
    this.planEdges = [];
    this.setSteps(this.buildSteps(this.selected));
    this.watchStatus(run.ticket_id);
    this.openChat(run.ticket_id);
  }

  public respond(action: string): void {
    const run = this.selected;
    if (!run) return;
    this.runsService.respondHil(run.ticket_id, action).subscribe({
      next: () => this.watchStatus(run.ticket_id),
      error: () => (this.chatError = 'The approval could not be sent.')
    });
  }

  /** A run's answer as readable text: the agent's text, not its JSON envelope. */
  public resultText(value: unknown): string {
    if (value == null || value === '') return '';
    return RunHistoryComponent.extractText(value);
  }

  /** A run's answer in the shape the chat renderer draws (text, chart, diagram).
   *
   * Null for anything else, so the renderer falls back to the readable text
   * instead of being handed a record it cannot draw - which is what a run
   * executed by the engines returns.
   */
  public resultResponse(value: unknown): Record<string, unknown> | null {
    if (!value || typeof value !== 'object') return null;
    const isEnvelope = RESPONSE_PART_KEYS.some((key) => key in (value as object));
    return isEnvelope ? (value as Record<string, unknown>) : null;
  }

  // ── Insights chat ─────────────────────────────────────────────────────────

  public ask(): void {
    const query = this.question.trim();
    const run = this.selected;
    if (!query || !run || this.chatEventId == null || this.isAsking) return;
    const turn = ++this.askTurn;
    this.isAsking = true;
    this.chatError = '';
    this.resetStreamingTurn();
    this.chatLines = [...this.chatLines, { id: -Date.now(), author: 'user', text: query, response: null, timestamp: new Date() }];
    this.question = '';
    const eventId = this.chatEventId;
    let sendError = '';
    const done = this.waitForReply(String(eventId));
    this.chatService.sendWorkspaceChat({
      event_id: eventId,
      template_id: sessionStorage.getItem('template_id') ?? undefined,
      project_id: sessionStorage.getItem('project_id') ?? '',
      user_id: sessionStorage.getItem('user_id') ?? '',
      query
    }).subscribe({
      error: (err) => {
        sendError = err?.error?.detail ?? 'The question could not be sent.';
        this.streamAbort?.abort();
      }
    });
    done.then((error) => this.zone.run(() => {
      // Stopped, or the user moved to another run meanwhile: this turn is over.
      if (turn !== this.askTurn || this.selected?.ticket_id !== run.ticket_id) return;
      this.isAsking = false;
      this.chatError = sendError || error;
      if (this.chatError) {
        this.settleStreamingLine();
        return;
      }
      // The stored turn carries the same trace and usage the live one showed.
      this.loadChat(eventId, run.ticket_id, false);
    }));
  }

  /** Stop waiting for the answer: the run keeps going on the server, the thread moves on. */
  public stopAsk(): void {
    if (!this.isAsking) return;
    this.askTurn++;
    this.streamAbort?.abort();
    clearTimeout(this.replyTimer);
    const stoppedText = '⏹ Stopped by user';
    if (this.streamingLineId != null) {
      this.settleStreamingLine(stoppedText);
    } else {
      this.chatLines = [...this.chatLines, { id: -Date.now(), author: 'assistant', text: stoppedText, response: null, timestamp: new Date() }];
    }
    this.isAsking = false;
    this.chatError = '';
  }

  public formatTimestamp(timestamp: Date): string {
    return timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  public usageText(line: ChatLine): string {
    return line.usage ? formatChatUsage(line.usage) : '';
  }

  public hasTrace(line: ChatLine): boolean {
    return !!line.thinkingText || !!line.todos?.length || !!line.toolCalls?.length;
  }

  /** An agent line still waiting on its answer: the trace says the run is going, not that it is done. */
  public isAwaitingAnswer(line: ChatLine): boolean {
    return !!line.streaming && !line.text && !line.response;
  }

  private openChat(ticketId: string): void {
    this.askTurn++;
    this.streamAbort?.abort();
    clearTimeout(this.replyTimer);
    this.chatLines = [];
    this.chatError = '';
    this.isAsking = false;
    this.chatEventId = null;
    this.resetStreamingTurn();
    this.runsService.openRunChat(ticketId).subscribe({
      next: ({ event_id }) => {
        if (this.selected?.ticket_id !== ticketId) return;
        this.chatEventId = event_id;
        this.loadChat(event_id, ticketId, true);
      },
      error: () => (this.chatError = 'The chat for this run could not be opened.')
    });
  }

  private loadChat(eventId: number, ticketId: string, jumpToLatest: boolean): void {
    this.chatService.listEventChats(String(eventId), 50, 0).subscribe({
      next: (res) => {
        if (this.selected?.ticket_id !== ticketId) return;
        const entries = [...(res?.data ?? [])].sort((a, b) =>
          (a.timestamp ?? '').localeCompare(b.timestamp ?? ''));
        this.chatLines = entries.map((e) => this.toLine(e));
        // A freshly opened thread lands on its newest message; a reload after a
        // turn only follows when the user is already at the bottom.
        if (jumpToLatest) {
          setTimeout(() => this.chatShell?.jumpToLatest());
        }
      },
      error: () => undefined
    });
  }

  private toLine(entry: EventChatEntry): ChatLine {
    let message: unknown = entry.message;
    if (typeof message === 'string') {
      try { message = JSON.parse(message); } catch { /* plain text */ }
    }
    const source = (message as { response?: unknown })?.response ?? message;
    const isEnvelope = !!source && typeof source === 'object' && !Array.isArray(source)
      && RESPONSE_PART_KEYS.some((key) => key in (source as object));
    // The API returns the question and the answer under the same chat id.
    return {
      id: entry.is_system ? entry.id * 2 + 1 : entry.id * 2,
      author: entry.is_system ? 'assistant' : 'user',
      text: RunHistoryComponent.extractText(entry.message),
      response: entry.is_system && isEnvelope ? (source as Record<string, unknown>) : null,
      ...(entry.is_system ? parseTraceFrames(entry.trace) ?? {} : {}),
      timestamp: RunHistoryComponent.parseServerDate(entry.timestamp)
    };
  }

  // ── Insights chat: live turn ──────────────────────────────────────────────

  private resetStreamingTurn(): void {
    this.streamingLineId = null;
    this.streamingThinking = '';
    this.streamingTodos = undefined;
    this.streamingToolCalls = [];
    this.streamingUsage = null;
  }

  /** A trace frame from the turn in flight: thinking, plan, tools or usage. */
  private onTurnFrame(type: string, data: Record<string, unknown>): void {
    if (type === 'thinking' && typeof data['text'] === 'string') {
      this.streamingThinking += data['text'];
    } else if (type === 'todo' && Array.isArray(data['todos'])) {
      this.streamingTodos = data['todos'] as TodoItem[];
    } else if (type === 'tool_start' && typeof data['tool'] === 'string') {
      this.streamingToolCalls = [...this.streamingToolCalls, { id: `tool-${this.toolSeq++}`, tool: data['tool'], status: 'running' }];
    } else if (type === 'tool_end') {
      this.streamingToolCalls = settleToolCall(this.streamingToolCalls, typeof data['tool'] === 'string' ? data['tool'] : undefined);
    } else if (type === 'usage') {
      this.streamingUsage = parseChatUsage(data['usage']) ?? this.streamingUsage;
    } else {
      return;
    }
    this.upsertStreamingLine();
  }

  private streamingFields(): Partial<ChatLine> {
    return {
      thinkingText: this.streamingThinking || undefined,
      todos: this.streamingTodos,
      toolCalls: this.streamingToolCalls.length ? this.streamingToolCalls : undefined,
      usage: this.streamingUsage ?? undefined
    };
  }

  private upsertStreamingLine(): void {
    if (this.streamingLineId == null) {
      const id = -Date.now();
      this.streamingLineId = id;
      this.chatLines = [...this.chatLines, { id, author: 'assistant', text: '', response: null, streaming: true, ...this.streamingFields(), timestamp: new Date() }];
      return;
    }
    const lineId = this.streamingLineId;
    this.chatLines = this.chatLines.map((line) => (
      line.id === lineId ? { ...line, streaming: true, ...this.streamingFields() } : line
    ));
  }

  /** Close the live line: tools settle, the card collapses, `text` replaces the answer when given. */
  private settleStreamingLine(text?: string): void {
    if (this.streamingLineId == null) return;
    const lineId = this.streamingLineId;
    this.streamingToolCalls = settleAllToolCalls(this.streamingToolCalls);
    this.chatLines = this.chatLines.map((line) => (
      line.id === lineId ? { ...line, streaming: false, ...this.streamingFields(), ...(text == null ? {} : { text }) } : line
    ));
    this.streamingLineId = null;
  }

  /** Server timestamps are naive UTC; read them as UTC. */
  private static parseServerDate(value?: string | null): Date {
    if (!value) return new Date();
    const zoned = /(?:z|[+-]\d{2}:?\d{2})$/i.test(value);
    const parsed = new Date(zoned ? value : `${value}Z`);
    return isNaN(parsed.getTime()) ? new Date() : parsed;
  }

  /**
   * Resolves when the turn ends: '' on done, an error message otherwise. The
   * trace frames on the way (thinking, plan, tools, usage) feed the live line;
   * tokens are working-out from every agent in the chain, so they are not shown.
   */
  private waitForReply(eventId: string): Promise<string> {
    this.streamAbort?.abort();
    const controller = new AbortController();
    this.streamAbort = controller;
    // Only total silence times the turn out: a frame of any kind pushes it back.
    const armTimer = (): void => {
      clearTimeout(this.replyTimer);
      this.replyTimer = setTimeout(() => controller.abort(), CHAT_TIMEOUT_MS);
    };
    armTimer();
    const headers: Record<string, string> = { Accept: 'text/event-stream', ...RunHistoryComponent.authHeaders() };

    return fetch(this.chatService.getWorkspaceSseUrl(eventId), {
      headers, credentials: 'include', signal: controller.signal
    }).then(async (response) => {
      if (!response.ok || !response.body) return 'The answer could not be streamed.';
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (done) return '';
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() ?? '';
        for (const block of blocks) {
          const type = /^event:\s*(.+)$/m.exec(block)?.[1]?.trim();
          if (!type) continue;
          armTimer();
          const data = RunHistoryComponent.frameData(block);
          if (type === 'done') {
            // The done frame carries the turn's final usage; it wins over the live frames.
            if (data['usage']) this.zone.run(() => this.onTurnFrame('usage', { usage: data['usage'] }));
            return '';
          }
          if (type === 'error') return RunHistoryComponent.errorText(JSON.stringify(data));
          if (type !== 'token') this.zone.run(() => this.onTurnFrame(type, data));
        }
      }
    }).catch(() => (controller.signal.aborted ? 'No answer arrived in time.' : 'The answer could not be streamed.'))
      .finally(() => {
        clearTimeout(this.replyTimer);
        controller.abort();
      });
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

  // ── Run status ────────────────────────────────────────────────────────────

  /** Loads the selected run's status and flow once; the stream says when to reload. */
  private watchStatus(ticketId: string): void {
    this.statusSub?.unsubscribe();
    const noFlow: RunFlow = { steps: [] };
    this.statusSub = forkJoin({
      status: this.runsService.getStatus(ticketId),
      // The flow is extra detail: when it fails the run still shows.
      flow: this.runsService.getFlow(ticketId).pipe(catchError(() => of(noFlow)))
    }).pipe(catchError(() => EMPTY)).subscribe(({ status, flow }) => {
      if (this.selected?.ticket_id !== ticketId) return;
      this.selected = { ...this.selected, ...status, node_states: flow.node_states ?? this.selected.node_states };
      this.planSteps = flow.steps ?? [];
      this.planEdges = flow.edges ?? [];
      this.setSteps(this.buildSteps(this.selected));
    });
  }

  // ── Run stream (SSE) ──────────────────────────────────────────────────────

  /**
   * One SSE connection for the whole screen, the same way the chat streams:
   * `ready` on (re)connect triggers a list reload to catch up on anything
   * missed while disconnected, then each `run` frame is one run that changed.
   */
  private openRunStream(): void {
    if (this.destroyed) return;
    const controller = new AbortController();
    this.runStream = controller;
    fetch(this.runsService.streamUrl, {
      headers: { Accept: 'text/event-stream', ...RunHistoryComponent.authHeaders() },
      credentials: 'include',
      signal: controller.signal
    }).then(async (response) => {
      if (!response.ok || !response.body) throw new Error(`stream ${response.status}`);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() ?? '';
        for (const block of blocks) this.zone.run(() => this.onStreamBlock(block));
      }
    }).catch(() => undefined).finally(() => {
      if (this.destroyed || controller.signal.aborted) return;
      // Dropped: try again with backoff.
      this.streamRetryTimer = setTimeout(() => this.openRunStream(), this.streamRetryMs);
      this.streamRetryMs = Math.min(this.streamRetryMs * 2, STREAM_RETRY_MAX_MS);
    });
  }

  private onStreamBlock(block: string): void {
    const type = /^event:\s*(.+)$/m.exec(block)?.[1]?.trim();
    if (type === 'ready') {
      this.streamRetryMs = STREAM_RETRY_MIN_MS;
      // The first load is still on its way and will bring the same rows;
      // asking again here only cancelled it, and a stream that reconnected
      // often cancelled every attempt, leaving the spinner up for good.
      if (this.isLoadingRuns) return;
      this.selectNewestOnLoad = true;
      this.onFiltersChanged();
      return;
    }
    if (type !== 'run') return;
    const data = block.split(/\r?\n/).filter((l) => l.startsWith('data:')).map((l) => l.slice(5).trim()).join('\n');
    let run: WorkflowRun;
    try { run = JSON.parse(data) as WorkflowRun; } catch { return; }
    this.applyRunUpdate(run);
  }

  /** Puts a changed run into the list (or takes it out) and refreshes it if shown. */
  private applyRunUpdate(run: WorkflowRun): void {
    const others = this.runs.filter((r) => r.ticket_id !== run.ticket_id);
    const known = others.length !== this.runs.length;
    this.seenTickets.add(run.ticket_id);
    // A new scheduled run means the schedule has moved on to its next slot.
    if (!known && run.trigger === 'schedule') this.loadSchedule();
    const listed = this.matchesFilters(run);
    if (!listed) {
      this.runs = others;
    } else if (known) {
      this.runs = this.runs.map((r) => (r.ticket_id === run.ticket_id ? { ...r, ...run } : r));
    } else {
      this.runs = [run, ...others];
    }
    if (this.selected?.ticket_id === run.ticket_id) {
      const statusChanged = this.selected.status !== run.status;
      this.selected = { ...this.selected, ...run };
      this.setSteps(this.buildSteps(this.selected));
      // Node progress arrives on the frame itself; only a status change
      // (approval request, result) needs the full record.
      if (statusChanged) this.watchStatus(run.ticket_id);
    } else if (!this.selected || (!known && listed)) {
      // A run that just started is the one to watch: it takes the selection.
      this.select(run);
    }
  }

  /** The list API's filters, applied to a run the stream pushed. */
  private matchesFilters(run: WorkflowRun): boolean {
    if (this.statusFilter && run.status !== this.statusFilter) return false;
    if (this.scheduledOnly && run.trigger !== 'schedule') return false;
    // Dates bound the day the run was submitted, in the viewer's zone like the API.
    const day = RunHistoryComponent.localDay(run.submitted_at);
    if (this.dateFrom && day && day < this.dateFrom) return false;
    if (this.dateTo && day && day > this.dateTo) return false;
    const needle = this.search.trim().toLowerCase();
    return !needle || [run.ticket_id, run.title, run.description]
      .some((v) => (v ?? '').toLowerCase().includes(needle));
  }

  /** A timestamp's calendar day where the viewer is, as yyyy-MM-dd. */
  private static localDay(value?: string | null): string {
    if (!value) return '';
    const date = new Date(value);
    if (isNaN(date.getTime())) return '';
    const pad = (n: number): string => String(n).padStart(2, '0');
    return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
  }

  /** Minutes east of UTC where the viewer is, so the API can bound days the way the pickers show them. */
  private static tzOffsetMinutes(): number {
    return -new Date().getTimezoneOffset();
  }

  private static authHeaders(): Record<string, string> {
    const headers: Record<string, string> = {};
    const loginToken = sessionStorage.getItem('loginToken');
    const csrfToken = sessionStorage.getItem('csrfToken');
    if (loginToken) {
      headers['login-token'] = loginToken;
      headers['Authorization'] = `Bearer ${loginToken}`;
    }
    if (csrfToken) headers['x-csrf-token'] = csrfToken;
    return headers;
  }

  /**
   * The run as a chain: how it started, the workflow's plan steps, how it
   * ended. Every engine event names the node it reports on (the plan step
   * id), so each step carries its own state and turns green as soon as that
   * step finishes. A later event for a node replaces an earlier one, so a
   * node that failed and was retried ends green like any other.
   */
  private buildSteps(run: WorkflowRunStatus): FlowStep[] {
    const status = run.status;
    const started = status !== 'PENDING';
    const steps: FlowStep[] = [
      { label: run.trigger === 'schedule' ? 'Triggered by schedule' : 'Submitted', state: 'done', at: run.scheduled_for ?? run.submitted_at }
    ];
    if (this.planSteps.length) {
      // A retry node repeats the step before it rather than carrying the run
      // forward, so it is not a place in the sequence: it hangs off the step
      // it re-runs, joined by the two edges that leave and rejoin, the way
      // the platform's Orchestration view draws it.
      for (const step of this.planSteps) {
        if (step.retry_of) continue;
        const branch = this.planSteps
          .filter((s) => s.retry_of === step.id)
          .map((retry) => ({
            ...this.flowStep(run, retry, status, false),
            // The box sits against the step it repeats and the edges either
            // side say what it is, so repeating that whole title in it only
            // makes the box large and says nothing new.
            label: 'Retry',
            detail: null,
            intoLabel: this.edgeLabel(step.id, retry.id),
            outLabel: this.planEdges.find((e) => e.from === retry.id)?.label ?? null
          }));
        const next = this.planSteps.find((s) => !s.retry_of && this.edgeLabel(step.id, s.id) !== null && s.id !== step.id);
        steps.push({
          ...this.flowStep(run, step, status),
          branch,
          nextLabel: next ? this.edgeLabel(step.id, next.id) : null
        });
      }
    } else {
      steps.push({ label: started ? 'Execution started' : 'Waiting to start', state: started ? 'done' : 'active' });
    }
    if (status === 'AWAITING_HIL' || run.hil_request) {
      steps.push({ label: 'Waiting for approval', state: status === 'AWAITING_HIL' ? 'active' : 'done' });
    }
    if (status === 'FAILED') {
      steps.push({ label: 'Failed', state: 'failed', at: run.updated_at });
    } else {
      steps.push({
        label: 'Completed',
        state: status === 'COMPLETED' ? 'done' : started ? 'active' : 'waiting',
        at: status === 'COMPLETED' ? run.updated_at : null
      });
    }
    return steps;
  }

  // ── Text helpers ──────────────────────────────────────────────────────────

  /**
   * A step event's time: epoch seconds or milliseconds from the engine,
   * null when it sent none.
   */
  /**
   * Stores the rows and lays the canvas out from them. A newly selected run
   * is fitted to the viewport once drawn (the viewport only exists after the
   * next render); a live update to the same run keeps the user's view and
   * only brings the node that started running into it.
   */
  private setSteps(steps: FlowStep[]): void {
    this.steps = steps;
    this.graph = RunHistoryComponent.layout(steps);
    const fresh = this.selected?.ticket_id !== this.graphRunId;
    this.graphRunId = this.selected?.ticket_id;
    if (fresh) this.revealedNode = undefined;
    afterNextRender(() => {
      const view = this.graphTransform;
      if (fresh) this.fitGraph();
      this.observeViewport();
      this.revealRunningNode();
      // This runs after change detection, so a moved view needs its own pass.
      if (view !== this.graphTransform) this.cdr.detectChanges();
    }, { injector: this.injector });
  }

  /**
   * Pans the viewport the least it needs to so the node being executed is
   * wholly visible, once per node: after that the user may pan away from it.
   */
  private revealRunningNode(): void {
    const viewport = this.graphViewport?.nativeElement;
    const canvas = this.graphCanvas?.nativeElement;
    const node = this.graph.nodes.find((n) => n.step.running);
    if (!viewport || !canvas || !node) return;
    const key = `${node.retry ? 'retry' : 'step'}:${node.step.label}@${node.y}`;
    if (key === this.revealedNode) return;
    this.revealedNode = key;
    // The user is dragging: they are looking somewhere on purpose.
    if (this.isPanning) return;
    const scale = this.graphScale;
    const left = this.panX + (canvas.offsetLeft + node.x) * scale;
    const top = this.panY + (canvas.offsetTop + node.y) * scale;
    const right = left + NODE_W * scale;
    const bottom = top + NODE_H * scale;
    let dx = 0;
    let dy = 0;
    if (left < FIT_MARGIN) dx = FIT_MARGIN - left;
    else if (right > viewport.clientWidth - FIT_MARGIN) dx = viewport.clientWidth - FIT_MARGIN - right;
    if (top < FIT_MARGIN) dy = FIT_MARGIN - top;
    else if (bottom > viewport.clientHeight - FIT_MARGIN) dy = viewport.clientHeight - FIT_MARGIN - bottom;
    this.panX += dx;
    this.panY += dy;
  }

  /**
   * Places every box and works out the connector between each pair.
   *
   * The sequence runs straight down one column. A retry is not part of that
   * sequence, so it sits in a second column half a row lower, reached by an
   * elbow that leaves the step it repeats and rejoins above the next one,
   * each elbow carrying the condition the plan wrote on it. This is the shape
   * the platform's Orchestration view uses.
   */
  private static layout(steps: FlowStep[]): Graph {
    const nodes: GraphNode[] = [];
    const edges: GraphEdge[] = [];
    const mainX = PAD + LEFT_LANE;
    const retryX = mainX + NODE_W + COL_GAP;
    const mainCx = mainX + NODE_W / 2;
    const retryCx = retryX + NODE_W / 2;
    const leftX = PAD + LEFT_LANE / 2;
    const elbow = (points: Array<[number, number]>) =>
      points.map(([x, y], i) => `${i ? 'L' : 'M'}${x},${y}`).join(' ');

    // Rows first: a step with a retry needs the room for it underneath, so
    // the retry sits between that step and the next one and every connector
    // runs downward.
    const rows: Array<{ step: FlowStep; y: number; retry?: BranchStep; retryY: number }> = [];
    let y = PAD;
    for (const step of steps) {
      const retry = step.branch?.[0];
      const retryY = retry ? y + NODE_H + ROW_GAP / 2 : 0;
      rows.push({ step, y, retry, retryY });
      y = retry ? retryY + NODE_H + ROW_GAP / 2 : y + NODE_H + ROW_GAP;
    }

    rows.forEach((row, index) => {
      nodes.push({ step: row.step, x: mainX, y: row.y, retry: false });
      const next = rows[index + 1];
      const out = row.y + NODE_H;

      if (row.retry) {
        nodes.push({ step: row.retry, x: retryX, y: row.retryY, retry: true });
        const outY = out + ROW_GAP / 4;
        edges.push({
          d: elbow([[mainCx, out], [mainCx, outY], [retryCx, outY], [retryCx, row.retryY]]),
          label: row.retry.intoLabel,
          labelX: (mainCx + retryCx) / 2,
          labelY: outY
        });
        if (next) {
          const backY = row.retryY + NODE_H + ROW_GAP / 4;
          edges.push({
            d: elbow([[retryCx, row.retryY + NODE_H], [retryCx, backY], [mainCx, backY], [mainCx, next.y]]),
            label: row.retry.outLabel,
            labelX: (mainCx + retryCx) / 2,
            labelY: backY
          });
          // Success keeps to the left lane so it never lies on the return.
          const sY = out + ROW_GAP / 4;
          const jY = next.y - ROW_GAP / 4;
          edges.push({
            d: elbow([[mainCx, out], [mainCx, sY], [leftX, sY], [leftX, jY], [mainCx, jY], [mainCx, next.y]]),
            label: row.step.nextLabel,
            labelX: (leftX + mainCx) / 2,
            labelY: sY
          });
        }
      } else if (next) {
        edges.push({
          d: elbow([[mainCx, out], [mainCx, next.y]]),
          label: row.step.nextLabel,
          labelX: mainCx,
          labelY: (out + next.y) / 2
        });
      }
    });

    const right = nodes.some((node) => node.retry) ? retryX + NODE_W : mainX + NODE_W;
    const bottom = nodes.reduce((low, node) => Math.max(low, node.y + NODE_H), 0);
    return { nodes, edges, width: right + PAD, height: bottom + PAD };
  }

  /**
   * One plan node as a box: its title, who ran it and how it ended.
   *
   * ``onPath`` says whether the run had to pass through this node. A step in
   * the sequence did, so a finished run means it ran even if its event was
   * missed. A retry did not: the run only reaches it when the step failed, so
   * with nothing reported it has not run and must not be coloured as if it
   * had.
   */
  private flowStep(run: WorkflowRunStatus, step: PlanStep, status: RunStatus, onPath = true): FlowStep {
    const seen = run.node_states?.[step.id];
    const finished = status === 'COMPLETED';
    // A finished run has no node still running. The engine stops reporting
    // once the run settles, so a node whose last event said "running" is one
    // whose completion was never recorded: it ran, and the run succeeded, so
    // it reads as done rather than sitting mid-run for good.
    const state: FlowStep['state'] = seen
      ? (finished && seen.state === 'running' ? 'done' : NODE_STEP_STATE[seen.state])
      : onPath && finished ? 'done' : 'waiting';
    return {
      label: step.title,
      detail: step.agent,
      state,
      at: RunHistoryComponent.eventTime(seen?.at),
      running: seen?.state === 'running' && !TERMINAL.includes(status)
    };
  }

  /** What the plan wrote on the edge between two nodes, if anything. */
  private edgeLabel(from: string, to: string): string | null {
    return this.planEdges.find((edge) => edge.from === from && edge.to === to)?.label ?? null;
  }

  private static eventTime(value?: string | number | null): Date | null {
    const seconds = Number(value);
    return Number.isFinite(seconds) && seconds > 0 ? new Date(seconds > 1e12 ? seconds : seconds * 1000) : null;
  }

  private static extractText(message: unknown): string {
    let value: any = message;
    if (typeof value === 'string') {
      try { value = JSON.parse(value); } catch { return value; }
    }
    if (value && typeof value === 'object') {
      // A chat turn answers with the response envelope; a run executed by the
      // engines answers with its own record, whose readable part is the
      // summary it wrote. Without this the whole record was stringified and
      // the panel showed raw JSON.
      const candidates = [
        value?.text_response?.data,
        value?.execution_summary,
        value?.output,
        value?.text,
        value?.message
      ];
      const data = candidates.find((part) => typeof part === 'string' && part.trim());
      if (typeof data === 'string') return data;
      return JSON.stringify(value);
    }
    return value == null ? '' : String(value);
  }

  private static errorText(data: string): string {
    try {
      const parsed = JSON.parse(data);
      return parsed?.error ?? parsed?.message ?? 'The answer failed.';
    } catch {
      return data || 'The answer failed.';
    }
  }
}
