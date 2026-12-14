import {
  afterRenderEffect,
  ChangeDetectionStrategy,
  Component,
  computed,
  ElementRef,
  inject,
  input,
  signal,
  viewChild
} from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';

import { AoIconComponent } from '../../ui/icon/icon.component';
import { AoTheme, ThemeService } from '../../ui/theme/theme.service';

/**
 * Renders a Mermaid diagram from source (diagram_response parts, and
 * ```mermaid blocks in chat markdown).
 * On render failure the raw source stays visible in the <pre>.
 *
 * Mermaid is loaded lazily on first diagram render — a static import would
 * pull its ~90 chunks into every build and load it for users who never see
 * a diagram.
 */
let mermaidLoader:Promise<typeof import('mermaid').default> | null = null;

/** Mermaid has one global config, so the theme is set again before each draw. */
export function mermaidConfig(theme:AoTheme) {
  // 'strict', not 'loose': the source is the agent's own output, so a
  // diagram is model-generated text reachable by prompt injection. Loose
  // renders raw HTML in labels and enables `click` directives, which can
  // call JavaScript — no sanitizer sits in front of this the way one does
  // for chat markdown. Cost is that `<br/>` in a label prints literally;
  // if that matters, 'sandbox' is the next step up rather than 'loose'.
  return { startOnLoad: false, securityLevel: 'strict' as const, theme: theme === 'dark' ? 'dark' as const : 'default' as const };
}

/** Loads Mermaid once; a caller that sees a diagram coming can start it early. */
export async function loadMermaid():Promise<typeof import('mermaid').default> {
  mermaidLoader ??= import('mermaid').then(({ default: mermaid }) => {
    const dark = document.documentElement.dataset['theme'] === 'dark';
    mermaid.initialize(mermaidConfig(dark ? 'dark' : 'light'));
    return mermaid;
  });
  return mermaidLoader;
}

const MIN_SCALE = 0.5;
const MAX_SCALE = 4;
/** One wheel notch with Ctrl/⌘ held. */
const WHEEL_ZOOM = 1.1;

/**
 * Each source is drawn into a <pre> made for it: Mermaid replaces the
 * contents of the node it draws, so a template binding there would be cut
 * off after the first diagram and a changed source never drawn.
 *
 * A drawn diagram can be zoomed and panned: the tools under it, a drag
 * to move it, Ctrl/⌘ + wheel to zoom at the pointer. A plain wheel is left to
 * scroll the chat around it. At 1× the diagram fits the width it is given.
 */
@Component({
  selector: 'app-diagram-renderer',
  imports: [AoIconComponent, TranslatePipe],
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div
      #viewport
      class="dr-viewport"
      [class.dr-viewport--pannable]="drawn()"
      (pointerdown)="startPan($event)"
      (pointermove)="pan($event)"
      (pointerup)="endPan($event)"
      (pointercancel)="endPan($event)"
      (wheel)="wheelZoom($event)"
    >
      <div #stage class="dr-stage" [style.transform]="transform()"></div>
    </div>
    @if (drawn()) {
      <div class="dr-tools" role="toolbar" [attr.aria-label]="'AGENT_OS.DIAGRAM.DIAGRAM_ZOOM' | translate">
        <button type="button" class="dr-tool" [title]="'AGENT_OS.DIAGRAM.FIT' | translate" [attr.aria-label]="'AGENT_OS.DIAGRAM.FIT' | translate" (click)="fit()">
          <ao-icon name="maximize" [size]="14" />
        </button>
        <button type="button" class="dr-tool" [title]="'AGENT_OS.DIAGRAM.ZOOM_IN' | translate" [attr.aria-label]="'AGENT_OS.DIAGRAM.ZOOM_IN' | translate" (click)="zoom(1.2)">
          <ao-icon name="plus" [size]="14" />
        </button>
        <button type="button" class="dr-tool" [title]="'AGENT_OS.DIAGRAM.ZOOM_OUT' | translate" [attr.aria-label]="'AGENT_OS.DIAGRAM.ZOOM_OUT' | translate" (click)="zoom(0.8)">
          <ao-icon name="minus" [size]="14" />
        </button>
      </div>
    }
  `,
  styles: `
    :host {
      display: block;
      width: 100%;
      box-sizing: border-box;
      padding: var(--ao-space-2);
      border-radius: var(--ao-radius-sm);
      background: var(--ao-bg-surface);
      text-align: center;
    }
    .dr-viewport { overflow: hidden; touch-action: pan-y; }
    .dr-viewport--pannable { cursor: grab; user-select: none; }
    .dr-viewport--pannable:active { cursor: grabbing; }
    .dr-stage { transform-origin: 0 0; }
    .dr-tools { display: flex; justify-content: flex-end; gap: 2px; margin-top: var(--ao-space-1); padding-top: var(--ao-space-1); border-top: var(--ao-border-width) solid var(--ao-border-default); }
    .dr-tool { display: flex; align-items: center; justify-content: center; width: var(--ao-hit-target); height: var(--ao-hit-target); border: 0; border-radius: var(--ao-radius-sm); background: transparent; color: var(--ao-text-muted); cursor: pointer; }
    .dr-tool:hover { background: var(--ao-bg-hover); color: var(--ao-text-primary); }
    .dr-tool:focus-visible { outline: none; box-shadow: var(--ao-focus-ring); }
  `
})
export class DiagramRendererComponent {
  public readonly source = input('');

  /** Whether the diagram drew; the raw source of a failed one is not zoomed. */
  protected readonly drawn = signal(false);
  protected readonly transform = computed(() => {
    return `translate(${this.x()}px, ${this.y()}px) scale(${this.scale()})`;
  });

  private readonly scale = signal(1);
  private readonly x = signal(0);
  private readonly y = signal(0);
  private readonly viewport = viewChild.required<ElementRef<HTMLElement>>('viewport');
  private readonly stage = viewChild.required<ElementRef<HTMLElement>>('stage');
  private drag:{ id:number; x:number; y:number } | null = null;
  private readonly themeService = inject(ThemeService);

  public constructor() {
    // After render: the stage it draws into exists by then.
    afterRenderEffect(() => {
      const source = this.source();
      // Read here so a theme switch redraws every diagram in the new colours.
      const theme = this.themeService.theme();
      const stage = this.stage().nativeElement;
      const node = document.createElement('pre');
      node.style.margin = '0';
      node.textContent = source;
      stage.replaceChildren(node);
      this.drawn.set(false);
      this.fit();
      if (!source) { return; }
      // Checked first: on a syntax error Mermaid would draw its own error
      // graphic over the source, which tells the reader nothing.
      loadMermaid()
        .then(async (mermaid) => {
          mermaid.initialize(mermaidConfig(theme));
          if (await mermaid.parse(source, { suppressErrors: true })) {
            await mermaid.run({ nodes: [node] });
            // A newer source may have replaced this one meanwhile.
            this.drawn.set(node.isConnected);
          }
        })
        .catch(() => { /* leave raw source visible on failure */ });
    });
  }

  public fit():void {
    this.scale.set(1);
    this.x.set(0);
    this.y.set(0);
  }

  /** Zooms by `factor` about the middle of the view. */
  public zoom(factor:number):void {
    const box = this.viewport().nativeElement.getBoundingClientRect();
    this.zoomAt(factor, box.width / 2, box.height / 2);
  }

  public wheelZoom(event:WheelEvent):void {
    if (!this.drawn() || !(event.ctrlKey || event.metaKey)) {
      return;
    }
    event.preventDefault();
    const box = this.viewport().nativeElement.getBoundingClientRect();
    this.zoomAt(event.deltaY < 0 ? WHEEL_ZOOM : 1 / WHEEL_ZOOM, event.clientX - box.left, event.clientY - box.top);
  }

  public startPan(event:PointerEvent):void {
    if (!this.drawn() || event.button !== 0) {
      return;
    }
    this.drag = { id: event.pointerId, x: event.clientX - this.x(), y: event.clientY - this.y() };
    this.viewport().nativeElement.setPointerCapture(event.pointerId);
  }

  public pan(event:PointerEvent):void {
    if (this.drag?.id !== event.pointerId) {
      return;
    }
    this.x.set(event.clientX - this.drag.x);
    this.y.set(event.clientY - this.drag.y);
  }

  public endPan(event:PointerEvent):void {
    if (this.drag?.id === event.pointerId) {
      this.drag = null;
    }
  }

  /** Keeps the point under (px, py) where it is while the scale changes. */
  private zoomAt(factor:number, px:number, py:number):void {
    const from = this.scale();
    const to = Math.min(MAX_SCALE, Math.max(MIN_SCALE, from * factor));
    const k = to / from;
    this.x.set(px - (px - this.x()) * k);
    this.y.set(py - (py - this.y()) * k);
    this.scale.set(to);
  }
}
