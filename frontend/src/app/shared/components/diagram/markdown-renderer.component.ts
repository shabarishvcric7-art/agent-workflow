import { ChangeDetectionStrategy, Component, computed, effect, input } from '@angular/core';
import { AoMarkdownComponent } from '../../ui/markdown/markdown.component';
import { DiagramRendererComponent, loadMermaid } from './diagram-renderer.component';

/** A run of a message: markdown, or the source of one Mermaid diagram. */
export interface IMarkdownSegment {
  mermaid:boolean;
  text:string;
}

/**
 * A closed ```mermaid fence at the start of a line (up to three spaces in, as
 * CommonMark allows), through a closing fence on a line of its own. A fence
 * still being streamed has no closing line yet, so it stays markdown — a code
 * block — until it is complete.
 */
const MERMAID_FENCE = /^ {0,3}```[ \t]*mermaid[^\n]*\n([\s\S]*?)\n {0,3}```[ \t]*$/gm;

/** The opening of a ```mermaid fence, closed or not. */
const MERMAID_OPENING = /^ {0,3}```[ 	]*mermaid/m;

/** Whether a message has a Mermaid diagram in it, even one still being written. */
export function hasMermaid(text:string):boolean {
  return MERMAID_OPENING.test(text);
}

/** Splits a message into markdown and the Mermaid diagrams fenced in it, in order. */
export function splitMermaid(text:string):IMarkdownSegment[] {
  const segments:IMarkdownSegment[] = [];
  let last = 0;
  for (const match of text.matchAll(MERMAID_FENCE)) {
    const before = text.slice(last, match.index).trim();
    if (before) { segments.push({ mermaid: false, text: before }); }
    if (match[1].trim()) { segments.push({ mermaid: true, text: match[1].trim() }); }
    last = match.index + match[0].length;
  }
  const rest = text.slice(last).trim();
  if (rest || !segments.length) { segments.push({ mermaid: false, text: rest }); }
  return segments;
}

/**
 * Renders a markdown string (text_response parts and plain-text fallbacks).
 * A fenced ```mermaid block in it is drawn as a diagram rather than shown as
 * code.
 */
@Component({
  selector: 'app-markdown-renderer',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [AoMarkdownComponent, DiagramRendererComponent],
  template: `
    @for (segment of segments(); track $index) {
      @if (segment.mermaid) {
        <app-diagram-renderer class="md-diagram" [source]="segment.text"></app-diagram-renderer>
      }
      @else {
        <ao-markdown [data]="segment.text" />
      }
    }
  `,
  styles: `
    :host { display: block; width: 100%; }
    .md-diagram { margin: var(--ao-space-2) 0; }
  `
})
export class MarkdownRendererComponent {
  public readonly data = input('');

  protected readonly segments = computed(() => {return splitMermaid(this.data() ?? '');});

  public constructor() {
    // Mermaid starts loading when a diagram's fence opens, not when it
    // closes, so the diagram draws as soon as it is complete.
    effect(() => {
      if (hasMermaid(this.data() ?? '')) {
        void loadMermaid();
      }
    });
  }
}
