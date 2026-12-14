import { ChangeDetectionStrategy, Component, input, ViewEncapsulation } from '@angular/core';
import { MarkdownComponent } from 'ngx-markdown';
import { provideAoMarkdown } from './markdown-options';

/**
 * Renders Markdown as the app's own prose: headings a small step above the body,
 * code in a quiet edged well, tables ruled and as wide as their content, scrolling
 * inside their frame rather than squeezing words or stretching the page.
 * The text is sanitised by ngx-markdown before it reaches the DOM.
 *
 * ```html
 * <ao-markdown [data]="skill.instructions" />
 * ```
 *
 * Encapsulation is off because ngx-markdown writes its tags at runtime, where
 * scoped styles cannot reach; every rule is therefore prefixed `ao-md`.
 */
@Component({
  selector: 'ao-markdown',
  imports: [MarkdownComponent],
  providers: [provideAoMarkdown()],
  template: '<markdown class="ao-md" [data]="data()" />',
  changeDetection: ChangeDetectionStrategy.OnPush,
  encapsulation: ViewEncapsulation.None,
  host: { class: 'ao-md-host' },
  styles: `
    ao-markdown.ao-md-host { display: block; min-width: 0; }
    .ao-md { display: block; color: var(--ao-text-secondary); font-size: var(--ao-fs-130); line-height: var(--ao-lh-155); overflow-wrap: break-word; }
    .ao-md > :first-child { margin-top: 0; }
    .ao-md > :last-child { margin-bottom: 0; }

    /* Headings: a small step each, always the body's family; never louder than the page around them. */
    .ao-md h1, .ao-md h2, .ao-md h3, .ao-md h4, .ao-md h5, .ao-md h6 { margin: var(--ao-space-4) 0 var(--ao-space-2); color: var(--ao-text-primary); font-weight: var(--ao-fw-650); line-height: var(--ao-lh-135); }
    .ao-md h1 { font-size: var(--ao-fs-160); }
    .ao-md h2 { font-size: var(--ao-fs-140); }
    .ao-md h3, .ao-md h4, .ao-md h5, .ao-md h6 { font-size: var(--ao-fs-130); }
    .ao-md strong { color: var(--ao-text-primary); font-weight: var(--ao-fw-650); }

    .ao-md p { margin: 0 0 var(--ao-space-3); }
    .ao-md ul, .ao-md ol { margin: 0 0 var(--ao-space-3); padding-left: var(--ao-space-5); }
    .ao-md li { margin: var(--ao-space-1) 0; }
    .ao-md li > ul, .ao-md li > ol { margin: var(--ao-space-1) 0 0; }
    .ao-md li::marker { color: var(--ao-text-muted); }
    .ao-md a { color: var(--ao-text-link); text-underline-offset: 2px; }
    .ao-md hr { margin: var(--ao-space-4) 0; border: 0; border-top: var(--ao-border-width) solid var(--ao-border-subtle); }
    .ao-md blockquote { margin: 0 0 var(--ao-space-3); padding: var(--ao-space-1) var(--ao-space-3); border-left: 3px solid var(--ao-border-strong); color: var(--ao-text-muted); }
    .ao-md img { max-width: 100%; border-radius: var(--ao-radius-md); }

    /* Code: inline as a quiet chip; blocks in an edged well that scrolls sideways rather than wrapping. */
    .ao-md code { padding: 1px 5px; border: var(--ao-border-width) solid var(--ao-border-subtle); border-radius: var(--ao-radius-xs); background: var(--ao-bg-sunken); color: var(--ao-text-primary); font-family: var(--ao-font-mono); font-size: 0.88em; }
    .ao-md pre { margin: 0 0 var(--ao-space-3); padding: var(--ao-space-3); overflow-x: auto; border: var(--ao-border-width) solid var(--ao-border-subtle); border-radius: var(--ao-radius-md); background: var(--ao-bg-sunken); line-height: var(--ao-lh-150); }
    .ao-md pre code { padding: 0; border: 0; background: none; font-size: var(--ao-fs-120); white-space: pre; }

    /* Tables: as wide as their content, scrolling inside their frame when that is wider than the reply.
       A cell stays on one line (ids and names would otherwise break at every hyphen); rows are ruled, not boxed. */
    .ao-md table { display: block; width: max-content; max-width: 100%; margin: 0 0 var(--ao-space-3); overflow-x: auto; border: var(--ao-border-width) solid var(--ao-border-default); border-radius: var(--ao-radius-md); border-collapse: separate; border-spacing: 0; font-size: var(--ao-fs-125); }
    .ao-md th, .ao-md td { padding: var(--ao-space-2) var(--ao-space-3); border-bottom: var(--ao-border-width) solid var(--ao-border-subtle); text-align: left; vertical-align: top; overflow-wrap: normal; word-break: normal; }
    .ao-md th, .ao-md td { white-space: nowrap; }
    .ao-md th { background: var(--ao-bg-sunken); color: var(--ao-text-primary); font-weight: var(--ao-fw-600); }
    .ao-md tr:last-child td { border-bottom: 0; }
    .ao-md tbody tr:hover td { background: var(--ao-bg-hover); }

    @media (forced-colors: active) { .ao-md table, .ao-md pre { border-color: CanvasText; } }
  `
})
export class AoMarkdownComponent {
  public readonly data = input.required<string>();
}
