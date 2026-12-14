import { booleanAttribute, ChangeDetectionStrategy, Component, input, model, output } from '@angular/core';

import { AoIconComponent } from '../icon/icon.component';
import { AoTextareaComponent } from '../textarea/textarea.component';

/**
 * Where a chat message is typed: one rounded card with the field on top and a
 * row of controls under it, ending in a round Send (Stop while a reply streams).
 *
 * ```html
 * <ao-chat-composer [(value)]="draft" placeholder="Ask anything" sendLabel="Send" (send)="send()">
 *   <button slot="start" ao-icon-button icon="plus" label="Attach files"></button>
 *   <button slot="start" ao-button variant="secondary">Golden dataset</button>
 * </ao-chat-composer>
 * ```
 *
 * Slots: `[slot=banner]` sits inside the card above the field (attachments, a
 * notice); `[slot=start]` is the left of the control row, where icon buttons are
 * drawn round; `[slot=end]` sits just before Send. Enter sends, Shift+Enter
 * breaks the line.
 */
@Component({
  selector: 'ao-chat-composer',
  imports: [AoIconComponent, AoTextareaComponent],
  template: `
    <ng-content select="[slot=banner]" />
    <textarea
      ao-textarea
      rows="1"
      class="field"
      [attr.aria-label]="placeholder()"
      [placeholder]="placeholder()"
      [value]="value()"
      [disabled]="disabled()"
      (input)="onInput($event)"
      (keydown)="onKeydown($event)"
    ></textarea>
    <div class="bar">
      <div class="bar__start"><ng-content select="[slot=start]" /></div>
      <div class="bar__end">
        <ng-content select="[slot=end]" />
        @if (busy()) {
          <!-- Always enabled while a reply streams: the reader must be able to interrupt at any point. -->
          <button type="button" class="send" [attr.aria-label]="stopLabel()" (click)="stop.emit()">
            <ao-icon name="square" [size]="14" />
          </button>
        } @else {
          <button type="button" class="send" [attr.aria-label]="sendLabel()" [disabled]="sendDisabled()" (click)="emitSend()">
            <ao-icon name="send" [size]="16" />
          </button>
        }
      </div>
    </div>
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: { '[class.is-disabled]': 'disabled()' },
  styles: `
    :host {
      display: flex;
      flex-direction: column;
      gap: var(--ao-space-2);
      box-sizing: border-box;
      min-width: 0;
      padding: var(--ao-space-3);
      border: var(--ao-border-width) solid var(--ao-input-border);
      border-radius: var(--ao-radius-xl);
      background: var(--ao-input-bg);
      box-shadow: var(--ao-shadow-sm);
      transition: border-color var(--ao-dur-fast) var(--ao-ease-out);
      /* Projected icon buttons in the row are round and outlined, like the pill buttons beside them. */
      --ao-icon-btn-radius: var(--ao-radius-pill);
      --ao-icon-btn-size: var(--ao-control-height);
      --ao-icon-btn-border: var(--ao-border-width) solid var(--ao-action-secondary-border);
    }
    :host(:hover) { border-color: var(--ao-input-border-hover); }
    :host(:focus-within) { border-color: var(--ao-input-border-focus); box-shadow: var(--ao-input-focus-ring); }

    /* The card is the field's frame, so the textarea draws none of its own. */
    :host .field,
    :host .field:hover,
    :host .field:focus {
      min-height: 0;
      padding: var(--ao-space-1) var(--ao-space-1) 0;
      border: 0;
      background: transparent;
      box-shadow: none;
      max-height: 30vh;
      resize: none;
    }

    .bar { display: flex; align-items: center; gap: var(--ao-space-2); min-width: 0; }
    .bar__start,
    .bar__end { display: flex; flex-wrap: wrap; align-items: center; gap: var(--ao-space-2); min-width: 0; }
    .bar__start { flex: 1 1 auto; }
    .bar__end { flex: none; }

    .send {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: var(--ao-control-height);
      height: var(--ao-control-height);
      padding: 0;
      border: 0;
      border-radius: var(--ao-radius-pill);
      background: var(--ao-action-primary-bg);
      color: var(--ao-action-primary-fg);
      cursor: pointer;
      transition: background var(--ao-dur-fast) var(--ao-ease-out);
    }
    .send:hover:not(:disabled) { background: var(--ao-action-primary-bg-hover); }
    .send:focus-visible { outline: none; box-shadow: var(--ao-focus-ring); }
    .send:disabled { background: var(--ao-bg-hover); color: var(--ao-text-disabled); cursor: not-allowed; }

    @media (forced-colors: active) {
      :host { border-color: FieldText; }
      .send { border: 1px solid ButtonText; }
    }
  `
})
export class AoChatComposerComponent {
  /** The draft; two-way. */
  public readonly value = model('');
  public readonly placeholder = input.required<string>();
  public readonly sendLabel = input.required<string>();
  public readonly stopLabel = input('Stop');
  public readonly sendDisabled = input(false, { transform: booleanAttribute });
  /** A reply is in flight: Send becomes Stop. */
  public readonly busy = input(false, { transform: booleanAttribute });
  /** Locks the field; the controls stay the host's to disable. */
  public readonly disabled = input(false, { transform: booleanAttribute });

  public readonly send = output();
  public readonly stop = output();

  public emitSend():void {
    if (!this.sendDisabled()) {
      this.send.emit();
    }
  }

  protected onInput(event:Event):void {
    this.value.set((event.target as HTMLTextAreaElement).value);
  }

  protected onKeydown(event:KeyboardEvent):void {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      this.emitSend();
    }
  }
}
