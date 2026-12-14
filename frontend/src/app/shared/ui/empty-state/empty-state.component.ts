import { ChangeDetectionStrategy, Component, input } from '@angular/core';

/** Centred "nothing here" panel. Project a call to action (an `ao-button`) as content. */
@Component({
  selector: 'ao-empty-state',
  template: `
    <h3 class="ao-empty__title">{{ title() }}</h3>
    @if (message()) { <p class="ao-empty__message">{{ message() }}</p> }
    <div class="ao-empty__action"><ng-content /></div>
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    :host {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 0;
      box-sizing: border-box;
            padding: var(--ao-empty-pad);
      border: var(--ao-border-width) dashed var(--ao-empty-border);
      border-radius: var(--ao-radius-xl);
      background: var(--ao-bg-surface);
      text-align: center;
    }
    .ao-empty__title { margin: 0 0 6px; color: var(--ao-empty-title-fg); font-size: var(--ao-fs-140); font-weight: var(--ao-fw-700); line-height: var(--ao-lh-140); }
    .ao-empty__message { max-width: 52ch; margin: 6px 0 0; color: var(--ao-empty-fg); font-size: var(--ao-fs-120); line-height: var(--ao-lh-140); }
    .ao-empty__action { margin-top: var(--ao-space-3); }
    .ao-empty__action:empty { display: none; }
  `
})
export class AoEmptyStateComponent {
  public readonly title = input.required<string>();
  public readonly message = input<string>('');
}
