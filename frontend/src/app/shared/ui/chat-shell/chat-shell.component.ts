import {
  afterNextRender,
  booleanAttribute,
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  DestroyRef,
  ElementRef,
  inject,
  input,
  model,
  output,
  viewChild,
  ViewEncapsulation
} from '@angular/core';

import { ChatScrollController } from '../../utilities/chat-scroll.util';
import { AoChatComposerComponent } from '../chat-composer/chat-composer.component';
import { AoIconComponent } from '../icon/icon.component';

/**
 * The body of a chat drawer: an actions row, the conversation, and the
 * composer pinned below it (the design's assistant panel, `.va-*`). It knows
 * nothing about transports or message shapes; the host projects its own
 * message list and keeps its own rendering.
 *
 * ```html
 * <ao-drawer flush [open]="true" title="Sales agent">
 *   <ao-chat-shell [(value)]="draft" [sendDisabled]="isSending" sendLabel="Send" (send)="send()">
 *     <button slot="actions" ao-button variant="secondary">Clear</button>
 *     <div class="ao-chat-reply">Hello</div>
 *   </ao-chat-shell>
 * </ao-drawer>
 * ```
 *
 * Slots: `[slot=actions]` is the row above the conversation; `[slot=banner]`
 * sits above the composer; `[slot=tools]` goes in the composer's control row
 * (see ao-chat-composer). `busy` turns Send into Stop (`stop`); `inputDisabled`
 * locks the field; `readOnly` drops the composer, leaving the banner. The
 * conversation follows new content while the reader is at the bottom, and
 * offers a jump back when they have scrolled up.
 *
 * Encapsulation is off so the projected messages can use the `ao-chat-*`
 * classes defined here: `-empty`, `-msg` (`--user`), `-reply`, `-error`,
 * `-typing`.
 */
@Component({
  selector: 'ao-chat-shell',
  imports: [AoChatComposerComponent, AoIconComponent],
  template: `
    <div class="ao-chat__actions"><ng-content select="[slot=actions]" /></div>

    <div class="ao-chat__body">
      <div #scroller class="ao-chat__scroll" role="log" aria-live="polite" [attr.aria-label]="conversationLabel() || null" (scroll)="onScroll()">
        <div #inner class="ao-chat__messages"><ng-content /></div>
      </div>

      @if (scroll.hasNewMessages) {
        <button type="button" class="ao-chat__jump ao-chat__jump--pill" (click)="jumpToLatest()">
          <ao-icon name="chevron-down" [size]="14" />{{ newMessagesLabel() }}
        </button>
      } @else if (scroll.showScrollToBottom) {
        <button type="button" class="ao-chat__jump" [attr.aria-label]="scrollLatestLabel()" (click)="jumpToLatest()">
          <ao-icon name="chevron-down" [size]="14" />
        </button>
      }
    </div>

    <div class="ao-chat__composer">
      <ng-content select="[slot=banner]" />
      @if (!readOnly()) {
        <ao-chat-composer
          [(value)]="value"
          [placeholder]="placeholder()"
          [sendLabel]="sendLabel()"
          [stopLabel]="stopLabel()"
          [sendDisabled]="sendDisabled()"
          [busy]="busy()"
          [disabled]="inputDisabled()"
          (send)="emitSend()"
          (stop)="stop.emit()"
        >
          <ng-container ngProjectAs="[slot=start]"><ng-content select="[slot=tools]" /></ng-container>
        </ao-chat-composer>
      }
    </div>
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  encapsulation: ViewEncapsulation.None,
  host: { class: 'ao-chat' },
  styles: `
    ao-chat-shell.ao-chat { display: flex; flex-direction: column; flex: 1 1 auto; min-height: 0; height: 100%; color: var(--ao-text-primary); }
    .ao-chat__actions { display: flex; flex: none; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: var(--ao-space-2); padding: var(--ao-space-2) var(--ao-space-4); border-bottom: var(--ao-border-width) solid var(--ao-chat-composer-border); }
    .ao-chat__actions:empty { display: none; }
    .ao-chat__body { position: relative; display: flex; flex: 1 1 auto; min-height: 0; }
    .ao-chat__scroll { flex: 1 1 auto; min-width: 0; overflow-y: auto; overscroll-behavior: contain; }
    .ao-chat__messages { display: flex; flex-direction: column; gap: var(--ao-space-3); box-sizing: border-box; min-height: 100%; padding: var(--ao-space-4); }

    .ao-chat__jump { position: absolute; right: var(--ao-space-4); bottom: var(--ao-space-3); display: inline-flex; align-items: center; justify-content: center; gap: var(--ao-space-1); min-width: var(--ao-hit-target); height: var(--ao-hit-target); padding: 0 var(--ao-space-2); border: var(--ao-border-width) solid var(--ao-border-default); border-radius: var(--ao-radius-pill); background: var(--ao-bg-raised); color: var(--ao-text-primary); font: inherit; font-size: var(--ao-fs-110); box-shadow: var(--ao-shadow-sm); cursor: pointer; }
    .ao-chat__jump:hover { background: var(--ao-bg-hover); }
    .ao-chat__jump:focus-visible { outline: none; box-shadow: var(--ao-focus-ring); }

    .ao-chat__composer { display: flex; flex: none; flex-direction: column; gap: var(--ao-space-2); padding: var(--ao-space-3); background: var(--ao-bg-surface); }
    .ao-chat__composer:empty { display: none; }

    .ao-chat-empty { display: flex; flex-direction: column; gap: var(--ao-space-1); margin: auto 0; text-align: center; }
    .ao-chat-empty strong { color: var(--ao-text-primary); font-size: var(--ao-fs-140); font-weight: var(--ao-fw-700); }
    .ao-chat-empty span { color: var(--ao-text-muted); font-size: var(--ao-fs-120); line-height: var(--ao-lh-150); }

    .ao-chat-msg { display: flex; flex-direction: column; align-items: flex-start; min-width: 0; }
    .ao-chat-msg--user { align-items: flex-end; }
    .ao-chat-reply { display: block; box-sizing: border-box; max-width: 100%; padding: var(--ao-chat-reply-pad); border: var(--ao-border-width) solid var(--ao-chat-reply-border); border-radius: var(--ao-radius-lg); background: var(--ao-chat-reply-bg); color: var(--ao-text-primary); font-size: var(--ao-fs-130); line-height: 1.6; overflow-wrap: anywhere; }
    .ao-chat-msg--user .ao-chat-reply { background: var(--ao-bg-selected); border-color: var(--ao-chip-selected-border); white-space: pre-wrap; }
    .ao-chat-reply--wide { width: 100%; }
    .ao-chat-error { padding: var(--ao-space-2) var(--ao-space-3); border: var(--ao-border-width) solid var(--ao-status-danger-border); border-radius: var(--ao-radius-md); background: var(--ao-status-danger-bg); color: var(--ao-status-danger-fg); font-size: var(--ao-fs-120); line-height: var(--ao-lh-150); overflow-wrap: anywhere; }
    .ao-chat-typing { color: var(--ao-text-muted); font-size: var(--ao-fs-120); }
    .ao-chat-meta { margin-top: var(--ao-space-1); color: var(--ao-text-muted); font-size: var(--ao-fs-100); }

    @media (prefers-reduced-motion: no-preference) {
      .ao-chat-typing { animation: ao-chat-pulse 1.4s ease-in-out infinite; }
    }
    @keyframes ao-chat-pulse { 50% { opacity: 0.5; } }
    @media (forced-colors: active) {
      .ao-chat-reply, .ao-chat-error, .ao-chat__jump { border-color: CanvasText; }
    }
  `
})
export class AoChatShellComponent {
  /** The draft; two-way. */
  public readonly value = model('');
  public readonly placeholder = input.required<string>();
  public readonly sendLabel = input.required<string>();
  public readonly sendDisabled = input(false, { transform: booleanAttribute });
  /** A reply is in flight: the send button becomes Stop. */
  public readonly busy = input(false, { transform: booleanAttribute });
  public readonly stopLabel = input('Stop');
  public readonly inputDisabled = input(false, { transform: booleanAttribute });
  /** Nothing can be typed: the field, send and tools are not drawn. Works as a bare attribute (`readOnly`). */
  public readonly readOnly = input(false, { transform: booleanAttribute });
  /** Names the conversation for screen readers. */
  public readonly conversationLabel = input('');
  public readonly scrollLatestLabel = input('Scroll to latest');
  public readonly newMessagesLabel = input('New messages');

  public readonly send = output();
  public readonly stop = output();

  /** Auto-scroll and the jump controls; read by the template. */
  public readonly scroll = new ChatScrollController();

  private readonly scroller = viewChild.required<ElementRef<HTMLElement>>('scroller');
  private readonly inner = viewChild.required<ElementRef<HTMLElement>>('inner');

  private readonly cdr = inject(ChangeDetectorRef);

  constructor() {
    const destroyRef = inject(DestroyRef);
    afterNextRender(() => {
      this.scroll.attach(this.scroller().nativeElement);
      if (typeof ResizeObserver === 'undefined') {
        return;
      }
      // Keeps the newest content in view as the projected list grows, but only
      // while the reader is at the bottom; otherwise the pill says there is more.
      const observer = new ResizeObserver(() => {
        this.scroll.onContentChanged();
        this.cdr.markForCheck();
      });
      observer.observe(this.inner().nativeElement);
      destroyRef.onDestroy(() => {
        observer.disconnect();
        this.scroll.attach(null);
      });
    });
  }

  public emitSend():void {
    if (this.sendDisabled()) {
      return;
    }
    this.send.emit();
    // Sending your own message always jumps to the latest.
    this.scroll.pinToBottom();
    globalThis.setTimeout(() => {
      this.scroll.scrollToBottom();
      this.cdr.markForCheck();
    });
  }

  public jumpToLatest():void {
    this.scroll.scrollToBottom(true);
  }

  protected onScroll():void {
    this.scroll.handleScroll();
  }
}
