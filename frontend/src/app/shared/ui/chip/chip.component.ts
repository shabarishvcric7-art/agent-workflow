import { booleanAttribute, ChangeDetectionStrategy, Component, input, output } from '@angular/core';

export type AoChipTone = 'neutral' | 'info' | 'success' | 'warning' | 'danger' | 'selected';

/**
 * Short label on a tinted pill. A filter chip that toggles is a button the
 * consumer wraps; `removable` adds a close mark for one that is only taken off.
 *
 * ```html
 * <ao-chip tone="selected" removable removeLabel="Remove Databricks filter" (removed)="clear()">Databricks</ao-chip>
 * ```
 */
@Component({
  selector: 'ao-chip',
  template: `
    <span class="ao-chip__label"><ng-content /></span>
    @if (removable()) {
      <button type="button" class="ao-chip__remove" [attr.aria-label]="removeLabel() || null" (click)="removed.emit()">×</button>
    }
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: { '[attr.data-tone]': 'tone()', '[class.ao-chip--removable]': 'removable()' },
  styles: `
    :host {
      --_bg: var(--ao-chip-bg);
      --_fg: var(--ao-chip-fg);
      --_border: var(--ao-chip-border);
      display: inline-flex;
      align-items: center;
      box-sizing: border-box;
      min-height: var(--ao-chip-height);
      max-width: 100%;
      padding: 0 var(--ao-chip-pad-x);
      border: var(--ao-border-width) solid var(--_border);
      border-radius: var(--ao-radius-pill);
      background: var(--_bg);
      color: var(--_fg);
      font-size: var(--ao-fs-100);
      font-weight: var(--ao-fw-600);
      line-height: var(--ao-lh-140);
      white-space: nowrap;
    }
    /* A removable chip is a control: it keeps a 24px target for its remove button. */
    :host(.ao-chip--removable) { min-height: var(--ao-chip-height-removable); gap: var(--ao-chip-remove-gap); padding-right: var(--ao-chip-remove-pad); }
    .ao-chip__label { min-width: 0; overflow: hidden; text-overflow: ellipsis; }
    .ao-chip__remove {
      position: relative;
      display: flex;
      flex: none;
      align-items: center;
      justify-content: center;
      width: var(--ao-chip-remove-size);
      height: var(--ao-chip-remove-height);
      padding: 0;
      border: 0;
      background: transparent;
      color: var(--ao-chip-remove-fg);
      font: inherit;
      font-size: var(--ao-fs-170);
      font-weight: var(--ao-fw-400);
      line-height: 1;
      cursor: pointer;
    }
    /* Reaches 24px square without moving the pill's own edges. */
    .ao-chip__remove::after { content: ''; position: absolute; inset: -3px -4px; }
    .ao-chip__remove:hover { color: var(--_fg); }
    .ao-chip__remove:focus-visible { outline: none; border-radius: var(--ao-radius-pill); box-shadow: var(--ao-focus-ring); }
    :host([data-tone='info']) { --_bg: var(--ao-status-info-bg); --_fg: var(--ao-status-info-fg); --_border: var(--ao-status-info-border); }
    :host([data-tone='success']) { --_bg: var(--ao-status-success-bg); --_fg: var(--ao-status-success-fg); --_border: var(--ao-status-success-border); }
    :host([data-tone='warning']) { --_bg: var(--ao-status-warning-bg); --_fg: var(--ao-status-warning-fg); --_border: var(--ao-status-warning-border); }
    :host([data-tone='danger']) { --_bg: var(--ao-status-danger-bg); --_fg: var(--ao-status-danger-fg); --_border: var(--ao-status-danger-border); }
    :host([data-tone='selected']) { --_bg: var(--ao-chip-selected-bg); --_fg: var(--ao-chip-selected-fg); --_border: var(--ao-chip-selected-border); }
    @media (forced-colors: active) {
      :host { border-color: CanvasText; }
      .ao-chip__remove { color: ButtonText; }
      .ao-chip__remove:focus-visible { outline: 2px solid Highlight; }
    }
  `
})
export class AoChipComponent {
  public readonly tone = input<AoChipTone>('neutral');
  /** Adds a close mark; `removed` fires when it is pressed. */
  public readonly removable = input(false, { transform: booleanAttribute });
  /** Names the close mark for screen readers, e.g. "Remove Databricks filter". */
  public readonly removeLabel = input('');

  public readonly removed = output();
}
