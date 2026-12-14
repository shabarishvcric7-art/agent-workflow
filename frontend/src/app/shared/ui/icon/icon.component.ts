import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

/** One entry per file in src/assets/icons. Add the SVG first, then the name here. */
export type AoIconName =
  | 'search' | 'chevron-down' | 'chevron-right' | 'chevron-left' | 'layout-dashboard' | 'store' | 'bot'
  | 'workflow' | 'library' | 'blocks' | 'database' | 'shield-check' | 'users' | 'settings' | 'bell'
  | 'navigation' | 'circle-help' | 'sliders-horizontal' | 'plus' | 'check' | 'x' | 'star' | 'menu'
  | 'panel-left' | 'sun' | 'moon' | 'log-out' | 'user' | 'external-link' | 'more-horizontal' | 'grid'
  | 'arrow-right' | 'info' | 'alert-triangle' | 'circle-alert' | 'circle-check' | 'trash' | 'clock' | 'server' | 'toolbox'
  | 'eye' | 'eye-off' | 'copy' | 'lock' | 'pencil' | 'file-text' | 'refresh-cw' | 'play' | 'download' | 'upload' | 'sparkles'
  | 'message-square' | 'send' | 'lightbulb' | 'circle' | 'minus' | 'maximize' | 'square' | 'paperclip' | 'thumbs-up' | 'thumbs-down' | 'rocket' | 'mail'
  | 'mic' | 'mic-off' | 'minimize' | 'chevron-up' | 'compass' | 'calendar' | 'message-check';

/**
 * Our own icon (one SVG per name in assets/icons) drawn as a CSS mask over currentColor, so it follows the text
 * colour in every theme. Decorative unless `label` is given.
 */
@Component({
  selector: 'ao-icon',
  template: '',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: {
    '[style.width.px]': 'size()',
    '[style.height.px]': 'size()',
    '[style.mask-image]': 'url()',
    '[attr.role]': 'label() ? "img" : null',
    '[attr.aria-label]': 'label() || null',
    '[attr.aria-hidden]': 'label() ? null : "true"'
  },
  styles: `
    :host {
      display: inline-block;
      flex: none;
      background-color: currentColor;
      mask-position: center;
      mask-repeat: no-repeat;
      mask-size: contain;
    }
    /* Forced colours repaints backgrounds with Canvas, which would blank the mask. */
    @media (forced-colors: active) {
      :host { forced-color-adjust: none; }
    }
  `
})
export class AoIconComponent {
  public readonly name = input.required<AoIconName>();
  /** Pixel size of the square box. */
  public readonly size = input<number>(16);
  /** Accessible name; leave empty for a purely decorative icon. */
  public readonly label = input<string>('');

  protected readonly url = computed(() => {return `url("assets/icons/${this.name()}.svg")`;});
}
