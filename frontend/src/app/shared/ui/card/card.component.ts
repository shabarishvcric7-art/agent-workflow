import { booleanAttribute, ChangeDetectionStrategy, Component, input, ViewEncapsulation } from '@angular/core';

/**
 * Surface for one item: media tile, header, body, footer.
 *
 * ```html
 * <ao-card interactive>
 *   <ao-icon slot="media" name="bot" />
 *   <div slot="header"><button class="ao-card__action">Title</button></div>
 *   Body text
 *   <div slot="footer"><button class="ao-card__secondary">Remove</button></div>
 * </ao-card>
 * ```
 *
 * `interactive` makes the whole card clickable WITHOUT nesting controls: mark
 * the one primary control `.ao-card__action` (its pseudo-element stretches over
 * the card) and any other control inside `.ao-card__secondary` so it stays
 * above that stretched hit area and clickable on its own.
 *
 * Encapsulation is off because the slotted content belongs to the consumer's
 * template, where Emulated styles from here cannot reach.
 */
@Component({
  selector: 'ao-card',
  template: `
    <div class="ao-card__head">
      <div class="ao-card__media"><ng-content select="[slot=media]" /></div>
      <div class="ao-card__header"><ng-content select="[slot=header]" /></div>
    </div>
    <div class="ao-card__body"><ng-content /></div>
    <div class="ao-card__footer"><ng-content select="[slot=footer]" /></div>
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
  encapsulation: ViewEncapsulation.None,
  host: { 'class': 'ao-card', '[class.ao-card--interactive]': 'interactive()' },
  styles: `
    ao-card.ao-card {
      position: relative;
      display: flex;
      flex-direction: column;
      box-sizing: border-box;
      min-width: 0;
      min-height: var(--ao-card-min-height);
      padding: var(--ao-card-padding);
      border: var(--ao-border-width) solid var(--ao-border-default);
      border-radius: var(--ao-radius-md);
      background: var(--ao-bg-surface);
      color: var(--ao-text-primary);
      box-shadow: var(--ao-card-shadow);
      transition: box-shadow var(--ao-dur-fast) var(--ao-ease-out), border-color var(--ao-dur-fast) var(--ao-ease-out), transform var(--ao-dur-fast) var(--ao-ease-out);
    }
    ao-card .ao-card__media:empty, ao-card .ao-card__footer:empty { display: none; }
    ao-card .ao-card__head { display: flex; align-items: flex-start; gap: var(--ao-card-head-gap); min-width: 0; }
    ao-card .ao-card__media { flex: none; }
    ao-card .ao-card__header { flex: 1 1 auto; min-width: 0; }
    ao-card .ao-card__body { flex: 1 1 auto; min-width: 0; margin: 6px 0; color: var(--ao-text-subtle); font-size: var(--ao-fs-105); line-height: var(--ao-lh-135); }
    ao-card .ao-card__footer { display: flex; align-items: center; gap: 6px; margin-top: auto; padding-top: var(--ao-card-foot-pad); border-top: var(--ao-border-width) solid var(--ao-card-foot-border); color: var(--ao-card-meta-fg); font-size: var(--ao-fs-95); line-height: var(--ao-lh-140); }

    ao-card.ao-card--interactive:hover { border-color: var(--ao-border-hover); box-shadow: var(--ao-shadow-md); transform: translateY(-1px); }
    ao-card.ao-card--interactive:focus-within { box-shadow: var(--ao-shadow-md); }
    ao-card .ao-card__action { all: unset; box-sizing: border-box; cursor: pointer; }
    ao-card .ao-card__action::after { content: ''; position: absolute; inset: 0; border-radius: inherit; }
    ao-card .ao-card__action:focus-visible::after { box-shadow: var(--ao-focus-ring); }
    ao-card .ao-card__secondary { position: relative; z-index: 1; }

    @media (forced-colors: active) {
      ao-card.ao-card { border-color: CanvasText; }
      ao-card .ao-card__action:focus-visible::after { outline: 2px solid Highlight; }
    }
  `
})
export class AoCardComponent {
  public readonly interactive = input(false, { transform: booleanAttribute });
}
