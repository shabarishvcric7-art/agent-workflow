import { booleanAttribute, ChangeDetectionStrategy, Component, computed, ElementRef, inject, input } from '@angular/core';

import { AoSpinnerComponent } from '../spinner/spinner.component';

export type AoButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'success' | 'discovery';
export type AoButtonSize = 'md' | 'sm';

/**
 * Styles a native `<button>` or `<a>`; the element keeps its own semantics.
 *
 * ```html
 * <button ao-button variant="primary" (click)="save()">Save</button>
 * <a ao-button variant="secondary" href="/docs"><ao-icon slot="start" name="plus" />Docs</a>
 * ```
 *
 * `slot="start"` / `slot="end"` place an icon either side of the label.
 * Corners follow the control radius; add `rounded` for the pill shape, which
 * the call-to-action pills (filters, the discovery chats) take. `discovery` is
 * the warm glass pill of the discovery chats. `success` and `danger` are the
 * green and red tones (Pass / Fail); `size="sm"` is the smaller button for such pairs.
 * `disabled` is an input (not the DOM property) so it works the same on `<a>`.
 */
@Component({
  selector: 'button[ao-button], a[ao-button]',
  imports: [AoSpinnerComponent],
  template: `
    @if (loading()) { <ao-spinner [size]="16" label="" /> }
    <ng-content select="[slot=start]" />
    <span class="ao-button__label"><ng-content /></span>
    <ng-content select="[slot=end]" />
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    '[attr.data-variant]': 'variant()',
    '[attr.data-size]': 'size() === "sm" ? "sm" : null',
    '[attr.data-loading]': 'loading() ? "" : null',
    '[attr.data-rounded]': 'rounded() ? "" : null',
    '[attr.disabled]': 'isNativeButton && inactive() ? "" : null',
    '[attr.aria-disabled]': '!isNativeButton && inactive() ? "true" : null',
    '[attr.tabindex]': '!isNativeButton && inactive() ? -1 : null',
    '[attr.aria-busy]': 'loading() ? "true" : null'
  },
  styles: `
    :host {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 7px;
      box-sizing: border-box;
      min-width: 24px;
      /* Same height as the input, search box and select: one control row. */
      height: var(--ao-control-height);
      padding: 0 var(--ao-button-pad-x);
      border: var(--ao-border-width) solid transparent;
      border-radius: var(--ao-radius-md);
      font: inherit;
      font-size: var(--ao-fs-120);
      font-weight: var(--ao-fw-700);
      line-height: var(--ao-lh-120);
      white-space: nowrap;
      text-decoration: none;
      cursor: pointer;
      transition: background-color var(--ao-dur-fast) var(--ao-ease-out), border-color var(--ao-dur-fast) var(--ao-ease-out);
    }

    :host([data-rounded]) { border-radius: var(--ao-radius-pill); }

    :host([data-variant='primary']) { background: var(--ao-action-primary-bg); color: var(--ao-action-primary-fg); }
    :host([data-variant='primary']:hover) { background: var(--ao-action-primary-bg-hover); }
    :host([data-variant='secondary']) { background: var(--ao-action-secondary-bg); border-color: var(--ao-action-secondary-border); color: var(--ao-action-secondary-fg); }
    :host([data-variant='secondary']:hover) { background: var(--ao-action-secondary-bg-hover); }
    :host([data-variant='ghost']) { background: var(--ao-action-ghost-bg); color: var(--ao-action-ghost-fg); }
    :host([data-variant='ghost']:hover) { background: var(--ao-action-ghost-bg-hover); }
    :host([data-variant='discovery']) { background: var(--ao-action-discovery-bg); border-color: var(--ao-action-discovery-border); box-shadow: var(--ao-action-discovery-shadow); color: var(--ao-action-discovery-fg); }
    :host([data-variant='discovery']:hover) { background: var(--ao-action-discovery-bg-hover); box-shadow: var(--ao-action-discovery-shadow-hover); }
    :host([data-variant='danger']) { background: var(--ao-status-danger-bg); border-color: var(--ao-status-danger-border); color: var(--ao-status-danger-fg); }
    :host([data-variant='danger']:hover) { border-color: var(--ao-status-danger-fg); }
    :host([data-variant='success']) { background: var(--ao-status-success-bg); border-color: var(--ao-status-success-border); color: var(--ao-status-success-fg); }
    :host([data-variant='success']:hover) { border-color: var(--ao-status-success-fg); }
    /* The chosen one of a pair (Fail with its form open): the tone's edge drawn in full. */
    :host([data-variant='danger'][aria-pressed='true']) { border-color: var(--ao-status-danger-fg); box-shadow: inset 0 0 0 1px var(--ao-status-danger-fg); }
    :host([data-variant='success'][aria-pressed='true']) { border-color: var(--ao-status-success-fg); box-shadow: inset 0 0 0 1px var(--ao-status-success-fg); }
    /* Small: for a pair of quick verdicts under a message, not a page's actions. */
    :host([data-size='sm']) { gap: 5px; height: var(--ao-control-height-sm); padding: 0 var(--ao-space-3); font-size: var(--ao-fs-110); }

    :host(:focus-visible) { outline: none; box-shadow: var(--ao-focus-ring); }
    :host([disabled]), :host([aria-disabled='true']) { opacity: 0.5; cursor: not-allowed; pointer-events: none; }
    :host([data-loading]) { cursor: progress; }

    @media (forced-colors: active) {
      :host { border-color: ButtonText; }
      :host(:focus-visible) { outline: 2px solid Highlight; }
      :host([disabled]), :host([aria-disabled='true']) { border-color: GrayText; color: GrayText; opacity: 1; }
    }
  `
})
export class AoButtonComponent {
  public readonly variant = input<AoButtonVariant>('secondary');
  public readonly size = input<AoButtonSize>('md');
  public readonly loading = input(false, { transform: booleanAttribute });
  public readonly rounded = input(false, { transform: booleanAttribute });
  public readonly disabled = input(false, { transform: booleanAttribute });

  protected readonly isNativeButton = inject<ElementRef<HTMLElement>>(ElementRef).nativeElement.tagName === 'BUTTON';
  protected readonly inactive = computed(() => {return this.disabled() || this.loading();});
}
