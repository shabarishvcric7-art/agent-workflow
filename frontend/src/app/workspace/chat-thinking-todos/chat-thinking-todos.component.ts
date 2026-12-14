import {
  afterRenderEffect,
  ChangeDetectionStrategy,
  Component,
  computed,
  DestroyRef,
  effect,
  ElementRef,
  inject,
  input,
  signal,
  untracked,
  viewChild
} from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';

import { AoIconComponent } from '../../shared/ui/icon/icon.component';
import { AoMarkdownComponent } from '../../shared/ui/markdown/markdown.component';
import { AgentLane, TodoItem, ToolCallEntry } from '../chat-trace.types';

/** One row of the plan checklist or the tool list. */
export interface IPlanDisplayItem {
  label:string;
  done:boolean;
  active:boolean;
}

/** A plan step's status, as the stream spells it, means finished. */
export function isPlanDone(status?:string):boolean {
  const s = (status ?? '').toLowerCase();
  return s === 'completed' || s === 'done' || s === 'complete';
}

/** A plan step's status, as the stream spells it, means under way. */
export function isPlanActive(status?:string):boolean {
  const s = (status ?? '').toLowerCase();
  return s === 'in_progress' || s === 'running' || s === 'active';
}

/**
 * The agent's live reasoning, plan checklist and tool calls, under one
 * collapsible "Thinking" section driven by the `thinking`, `todo`,
 * `tool_start` and `tool_end` stream events.
 *
 * Open while the message streams (the user can collapse it); it folds itself
 * away when the final answer lands. The reasoning is Markdown revealed with a
 * typewriter while text arrives; tool calls join the plan list (running shows
 * a spinner, done a check, and completed plan steps are struck through).
 * A multi-agent run adds one lane per delegated agent (frames tagged with a
 * `node`): its thinking, plan, tools and streamed text under the agent's name,
 * open while it runs and folded once done, unless the user toggles it.
 */
@Component({
  selector: 'app-chat-thinking-todos',
  imports: [TranslatePipe, AoIconComponent, AoMarkdownComponent],
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    @if (hasContent()) {
      <div class="tt">
        <button type="button" class="tt__toggle" [attr.aria-expanded]="expanded()" (click)="expanded.set(!expanded())">
          <ao-icon class="tt__chevron" [class.tt__chevron--open]="expanded()" name="chevron-right" [size]="14" />
          <ao-icon name="lightbulb" [size]="14" />
          <span>{{ 'AGENT_OS.AGENTS.THINKING.TITLE' | translate }}</span>
          <span class="tt__hint">{{ (expanded() ? 'AGENT_OS.AGENTS.THINKING.HIDE' : 'AGENT_OS.AGENTS.THINKING.SHOW') | translate }}</span>
        </button>

        @if (expanded()) {
          <div #body class="tt__body">
            @if (thinkingText().trim()) {
              <ao-markdown [data]="revealed()" />
              @if (isRevealing()) {
                <span class="tt__caret" aria-hidden="true"></span>
              }
            }

            @if (todoItems().length) {
              <div class="tt__title" [class.tt__title--divided]="thinkingText().trim()">{{ 'AGENT_OS.AGENTS.THINKING.PLAN' | translate }}</div>
              <ul class="tt__list">
                @for (item of todoItems(); track $index) {
                  <li class="tt__item" [class.tt__item--done]="item.done" [class.tt__item--active]="item.active">
                    @if (item.done) {
                      <ao-icon class="tt__icon tt__icon--done" name="circle-check" [size]="14" />
                    } @else if (item.active) {
                      <ao-icon class="tt__icon tt__icon--active" name="refresh-cw" [size]="14" />
                    } @else {
                      <ao-icon class="tt__icon" name="circle" [size]="14" />
                    }
                    <span class="tt__text" [class.tt__text--struck]="item.done">{{ item.label }}</span>
                  </li>
                }
              </ul>
            }

            @if (toolItems().length) {
              <div class="tt__title" [class.tt__title--divided]="thinkingText().trim() || todoItems().length">{{ 'AGENT_OS.AGENTS.THINKING.TOOLS' | translate }}</div>
              <ul class="tt__list">
                @for (item of toolItems(); track $index) {
                  <li class="tt__item" [class.tt__item--done]="item.done" [class.tt__item--active]="item.active">
                    @if (item.done) {
                      <ao-icon class="tt__icon tt__icon--done" name="circle-check" [size]="14" />
                    } @else {
                      <ao-icon class="tt__icon tt__icon--active" name="refresh-cw" [size]="14" />
                    }
                    <span class="tt__text">{{ item.label }}</span>
                  </li>
                }
              </ul>
            }

            <!-- One lane per delegated agent of a multi-agent run. -->
            @if (lanes().length) {
              <div class="tt__title" [class.tt__title--divided]="thinkingText().trim() || todoItems().length || toolItems().length">{{ 'AGENT_OS.AGENTS.THINKING.AGENTS' | translate }}</div>
              <ul class="tt__lanes">
                @for (lane of lanes(); track lane.node) {
                  <li class="tt__lane">
                    <button type="button" class="tt__lane-toggle" [attr.aria-expanded]="isLaneOpen(lane)" (click)="toggleLane(lane)">
                      <ao-icon class="tt__chevron" [class.tt__chevron--open]="isLaneOpen(lane)" name="chevron-right" [size]="14" />
                      @if (lane.status === 'done') {
                        <ao-icon class="tt__icon tt__icon--done" name="circle-check" [size]="14" />
                      } @else {
                        <ao-icon class="tt__icon tt__icon--active" name="refresh-cw" [size]="14" />
                      }
                      <span class="tt__lane-label">{{ lane.label }}</span>
                      <span class="tt__hint">{{ (lane.status === 'running' ? 'AGENT_OS.AGENTS.THINKING.LANE_WORKING' : 'AGENT_OS.AGENTS.THINKING.LANE_DONE') | translate }}</span>
                    </button>
                    @if (isLaneOpen(lane)) {
                      <div class="tt__lane-body">
                        @if (lane.thinkingText.trim()) {
                          <ao-markdown [data]="lane.thinkingText" />
                        }
                        @if (lane.todos?.length) {
                          <ul class="tt__list">
                            @for (todo of lane.todos; track $index) {
                              <li class="tt__item" [class.tt__item--done]="isDone(todo.status)" [class.tt__item--active]="isActive(todo.status)">
                                @if (isDone(todo.status)) {
                                  <ao-icon class="tt__icon tt__icon--done" name="circle-check" [size]="14" />
                                } @else if (isActive(todo.status)) {
                                  <ao-icon class="tt__icon tt__icon--active" name="refresh-cw" [size]="14" />
                                } @else {
                                  <ao-icon class="tt__icon" name="circle" [size]="14" />
                                }
                                <span class="tt__text" [class.tt__text--struck]="isDone(todo.status)">{{ todo.content }}</span>
                              </li>
                            }
                          </ul>
                        }
                        @if (lane.toolCalls.length) {
                          <ul class="tt__list">
                            @for (tool of lane.toolCalls; track tool.id) {
                              <li class="tt__item" [class.tt__item--done]="tool.status === 'done'" [class.tt__item--active]="tool.status === 'running'">
                                @if (tool.status === 'done') {
                                  <ao-icon class="tt__icon tt__icon--done" name="circle-check" [size]="14" />
                                } @else {
                                  <ao-icon class="tt__icon tt__icon--active" name="refresh-cw" [size]="14" />
                                }
                                <span class="tt__text">{{ tool.tool }}</span>
                              </li>
                            }
                          </ul>
                        }
                        @if (lane.text.trim()) {
                          <ao-markdown class="tt__lane-text" [data]="lane.text" />
                        }
                      </div>
                    }
                  </li>
                }
              </ul>
            }
          </div>
        }
      </div>
    }
  `,
  styles: `
    :host { display: block; margin-bottom: var(--ao-space-2); }

    .tt { overflow: hidden; border: var(--ao-border-width) solid var(--ao-border-default); border-radius: var(--ao-radius-md); background: var(--ao-bg-sunken); }
    .tt__toggle { display: flex; align-items: center; gap: var(--ao-space-1); width: 100%; min-height: var(--ao-hit-target); padding: var(--ao-space-1) var(--ao-space-3); border: 0; background: none; color: var(--ao-text-secondary); font: inherit; font-size: var(--ao-fs-110); font-weight: var(--ao-fw-650); text-transform: uppercase; cursor: pointer; }
    .tt__toggle:focus-visible { outline: none; box-shadow: var(--ao-focus-ring); }
    .tt__chevron { transition: transform var(--ao-dur-fast) var(--ao-ease-out); }
    .tt__chevron--open { transform: rotate(90deg); }
    .tt__hint { margin-left: auto; color: var(--ao-text-muted); font-size: var(--ao-fs-100); font-weight: var(--ao-fw-450); text-transform: none; }
    .tt__body { max-height: 220px; overflow-y: auto; padding: var(--ao-space-2) var(--ao-space-3); border-top: var(--ao-border-width) solid var(--ao-border-default); color: var(--ao-text-secondary); font-size: var(--ao-fs-120); line-height: var(--ao-lh-150); overflow-wrap: anywhere; }
    .tt__caret { display: inline-block; width: 6px; height: 12px; margin-left: 2px; border-radius: 1px; background: var(--ao-text-secondary); vertical-align: text-bottom; animation: tt-blink 0.9s step-end infinite; }

    .tt__title { margin: 0 0 var(--ao-space-1); color: var(--ao-text-muted); font-size: var(--ao-fs-100); font-weight: var(--ao-fw-700); letter-spacing: var(--ao-ls-dept); text-transform: uppercase; }
    .tt__title--divided { margin-top: var(--ao-space-2); padding-top: var(--ao-space-2); border-top: var(--ao-border-width) solid var(--ao-border-default); }
    .tt__list { display: flex; flex-direction: column; gap: 2px; margin: 0; padding: 0; list-style: none; }
    .tt__item { display: flex; align-items: flex-start; gap: var(--ao-space-2); color: var(--ao-text-muted); line-height: var(--ao-lh-140); }
    .tt__item--done { color: var(--ao-status-success-fg); }
    .tt__item--active { color: var(--ao-status-info-fg); font-weight: var(--ao-fw-550); }
    .tt__icon { margin-top: 1px; opacity: 0.6; }
    .tt__icon--done, .tt__icon--active { opacity: 1; }
    .tt__icon--active { animation: tt-spin 1.4s linear infinite; }
    .tt__text { flex: 1; overflow-wrap: anywhere; }
    .tt__text--struck { text-decoration: line-through; }

    .tt__lanes { display: flex; flex-direction: column; gap: var(--ao-space-1); margin: 0; padding: 0; list-style: none; }
    .tt__lane { border: var(--ao-border-width) solid var(--ao-border-default); border-radius: var(--ao-radius-sm); background: var(--ao-bg-surface); }
    .tt__lane-toggle { display: flex; align-items: center; gap: var(--ao-space-1); width: 100%; min-height: var(--ao-hit-target); padding: var(--ao-space-1) var(--ao-space-2); border: 0; background: none; color: var(--ao-text-primary); font: inherit; font-size: var(--ao-fs-120); cursor: pointer; }
    .tt__lane-toggle:focus-visible { outline: none; box-shadow: var(--ao-focus-ring); }
    .tt__lane-label { font-weight: var(--ao-fw-650); overflow-wrap: anywhere; text-align: left; }
    .tt__lane-body { display: flex; flex-direction: column; gap: var(--ao-space-2); padding: var(--ao-space-1) var(--ao-space-2) var(--ao-space-2) var(--ao-space-5); border-top: var(--ao-border-width) solid var(--ao-border-default); }
    .tt__lane-text { padding-top: var(--ao-space-2); border-top: var(--ao-border-width) dashed var(--ao-border-default); }

    @keyframes tt-spin { to { transform: rotate(360deg); } }
    @keyframes tt-blink { 50% { opacity: 0; } }
    @media (prefers-reduced-motion: reduce) {
      .tt__icon--active, .tt__caret { animation: none; }
      .tt__chevron { transition: none; }
    }
  `
})
export class ChatThinkingTodosComponent {
  public readonly thinkingText = input('');
  public readonly todos = input<TodoItem[]>([]);
  /** Tool calls appended to the plan list (running shows a spinner, done a check). */
  public readonly toolCalls = input<ToolCallEntry[]>([]);
  /** Per-agent lanes of a multi-agent run (frames tagged with a `node`). */
  public readonly lanes = input<AgentLane[]>([]);
  /** True while the parent message is still streaming (keeps the caret on). */
  public readonly streaming = input(false);

  /** Open while streaming; the user can collapse it via the toggle. */
  public readonly expanded = signal(true);

  public readonly hasContent = computed(() => {
    return !!this.thinkingText().trim() || this.todos().length > 0 || this.toolCalls().length > 0 || this.lanes().length > 0;
  });
  /** Plan checklist rows (done rows are struck through). */
  public readonly todoItems = computed<IPlanDisplayItem[]>(() => {
    return this.todos().map((todo) => {
      return { label: todo.content, done: isPlanDone(todo.status), active: isPlanActive(todo.status) };
    });
  });
  /** Tool-call rows. */
  public readonly toolItems = computed<IPlanDisplayItem[]>(() => {
    return this.toolCalls().map((call) => {
      return { label: call.tool, done: call.status === 'done', active: call.status === 'running' };
    });
  });
  public readonly revealed = computed(() => {return this.thinkingText().slice(0, this.shown());});
  public readonly isRevealing = computed(() => {
    return this.streaming() || this.shown() < this.thinkingText().length;
  });

  protected readonly isDone = isPlanDone;
  protected readonly isActive = isPlanActive;

  /** A lane is open while it runs, unless the user collapsed it; closed once done unless opened. */
  public isLaneOpen(lane:AgentLane):boolean {
    if (this.collapsedLanes().has(lane.node)) {
      return false;
    }
    return lane.status === 'running' || this.openedLanes().has(lane.node);
  }

  public toggleLane(lane:AgentLane):void {
    const open = this.isLaneOpen(lane);
    const opened = new Set(this.openedLanes());
    const collapsed = new Set(this.collapsedLanes());
    if (open) {
      opened.delete(lane.node);
      collapsed.add(lane.node);
    }
    else {
      collapsed.delete(lane.node);
      opened.add(lane.node);
    }
    this.openedLanes.set(opened);
    this.collapsedLanes.set(collapsed);
  }

  /** Lanes the user opened or collapsed, by node (signals, so OnPush redraws). */
  private readonly openedLanes = signal<ReadonlySet<string>>(new Set());
  private readonly collapsedLanes = signal<ReadonlySet<string>>(new Set());
  /** Characters of the reasoning the typewriter has revealed. */
  private readonly shown = signal(0);
  private readonly body = viewChild<ElementRef<HTMLElement>>('body');
  private revealTimer:ReturnType<typeof setInterval> | null = null;
  private lastStreaming:boolean | undefined;

  constructor() {
    inject(DestroyRef).onDestroy(() => {this.stopReveal();});

    effect(() => {
      const text = this.thinkingText();
      const streaming = this.streaming();
      untracked(() => {this.sync(text, streaming);});
    });

    // Follows the reveal down the box.
    afterRenderEffect(() => {
      this.revealed();
      const el = this.body()?.nativeElement;
      if (el) {
        el.scrollTop = el.scrollHeight;
      }
    });
  }

  private sync(text:string, streaming:boolean):void {
    // The final answer arrived (or the message was never live): fold away and
    // fast-forward the typewriter so re-opening shows the whole text.
    if (this.lastStreaming !== streaming && !streaming) {
      this.expanded.set(false);
      this.stopReveal();
      this.shown.set(text.length);
    }
    this.lastStreaming = streaming;

    // Text replaced rather than extended (a new run): start the reveal over.
    if (text.length < this.shown()) {
      this.shown.set(0);
      this.expanded.set(true);
    }
    if (this.shown() >= text.length) {
      return;
    }
    if (streaming) {
      this.startReveal();
    }
    else {
      this.shown.set(text.length);
    }
  }

  private startReveal():void {
    if (this.revealTimer !== null) {
      return;
    }
    this.revealTimer = setInterval(() => {
      const target = this.thinkingText().length;
      const remaining = target - this.shown();
      if (remaining <= 0) {
        this.stopReveal();
        return;
      }
      // Faster the further behind the live stream it is.
      this.shown.set(Math.min(target, this.shown() + Math.max(2, Math.ceil(remaining / 40))));
    }, 24);
  }

  private stopReveal():void {
    if (this.revealTimer !== null) {
      clearInterval(this.revealTimer);
      this.revealTimer = null;
    }
  }
}
