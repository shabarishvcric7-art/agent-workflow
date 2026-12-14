import { MARKED_OPTIONS, MarkedOptions, MarkedRenderer, provideMarkdown } from 'ngx-markdown';

// All markdown links open in a new tab without opener access.
// NOTE: use a plain function (not an arrow) so `this` is the active renderer
// marked binds at parse time — it carries `.parser`, which `parseInline` needs.
// Binding a standalone MarkedRenderer instead throws "Cannot read properties of
// undefined (reading 'parseInline')" on any link (marked v16).
export function markedOptionsFactory():MarkedOptions {
  const renderer = new MarkedRenderer();
  renderer.link = function (token) {
    const text = this.parser.parseInline(token.tokens ?? []);
    const href = token.href ?? '';
    if (!href) { return text; }
    const title = token.title ? ` title="${token.title}"` : '';
    return `<a href="${href}"${title} target="_blank" rel="noopener noreferrer">${text}</a>`;
  };
  return { renderer };
}

/** `provideMarkdown()` with every link opening in a new tab; use it wherever `<markdown>` is rendered. */
export function provideAoMarkdown():ReturnType<typeof provideMarkdown> {
  return provideMarkdown({ markedOptions: { provide: MARKED_OPTIONS, useFactory: markedOptionsFactory } });
}
