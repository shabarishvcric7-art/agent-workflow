import { Location } from '@angular/common';
import { Component, computed, EventEmitter, inject, Input, OnChanges, Output } from '@angular/core';
import { Router } from '@angular/router';
import { NgxEchartsDirective } from 'ngx-echarts';
import type { EChartsOption } from 'echarts';
import { PromptResult } from '../../shared/services/workspace-chat.service';
import { ArtifactRef } from '../../shared/services/artifacts.service';
import { artifactPageUrl } from '../../shared/ui/artifact-viewer/artifact-viewer.component';
import { copyTextToClipboard } from '../../shared/utilities/chat-clipboard.util';
import { envelopeFallbackMarkdown } from '../../shared/utilities/chat-answer.util';
import { environment } from '../../../environments/environment';
import { AoButtonComponent } from '../../shared/ui/button/button.component';
import { AoCardComponent } from '../../shared/ui/card/card.component';
import { AoChipComponent, AoChipTone } from '../../shared/ui/chip/chip.component';
import { AoEmptyStateComponent } from '../../shared/ui/empty-state/empty-state.component';
import { AoIconComponent } from '../../shared/ui/icon/icon.component';
import { DiagramRendererComponent } from '../../shared/components/diagram/diagram-renderer.component';
import { MarkdownRendererComponent } from '../../shared/components/diagram/markdown-renderer.component';
import { ThemeService } from '../../shared/ui/theme/theme.service';

interface PromptBadge {
  value: string;
  tone: AoChipTone;
}

/** A prompt result flattened into everything its card needs to render it. */
interface PromptCard {
  id: string;
  prompt: PromptResult;
  badges: PromptBadge[];
  tags: string[];
}

@Component({
  selector: 'app-chat-response-renderer',
  standalone: true,
  // No CommonModule: the template uses built-in control flow (@if / @for) and
  // no structural directives or pipes.
  imports: [
    AoButtonComponent,
    AoCardComponent,
    AoChipComponent,
    AoEmptyStateComponent,
    AoIconComponent,
    DiagramRendererComponent,
    MarkdownRendererComponent,
    NgxEchartsDirective,
  ],
  templateUrl: './chat-response-renderer.component.html',
  styleUrls: ['./chat-response-renderer.component.scss'],
})
export class ChatResponseRendererComponent implements OnChanges {
  /** Structured response envelope, or null for a plain-text reply. */
  @Input() public response: Record<string, unknown> | null = null;
  /** Plain/markdown text used when the envelope carries no prose of its own. */
  @Input() public fallbackText = '';
  @Input() public promptResults: PromptResult[] | null = null;
  /** HTML artifacts announced by live `artifact` frames before `done` lands. */
  @Input() public liveArtifacts: ArtifactRef[] | null = null;
  /** The user opened an artifact card: the chat shows it in its side panel. */
  @Output() public readonly openArtifact = new EventEmitter<ArtifactRef>();

  /** Parts resolved from the envelope, each rendered by its own block. */
  /** ECharts' own dark palette in dark mode, so axis and legend text stay readable; null is its light default. */
  public readonly chartTheme = computed(() => {return this.themeService.theme() === 'dark' ? 'dark' : null;});
  /** The dark palette paints its own background; the card's shows through instead. */
  public readonly chartMerge:EChartsOption = { backgroundColor: 'transparent' };

  public textMarkdown = '';
  public chartOptions: EChartsOption | null = null;
  public graphOptions: EChartsOption | null = null;
  public diagramSource = '';
  public imageSrc = '';
  public promptCards: PromptCard[] = [];
  /** One card per artifact this turn created or updated (latest version each). */
  public artifactCards: ArtifactRef[] = [];

  private readonly themeService = inject(ThemeService);
  private readonly router = inject(Router);
  private readonly location = inject(Location);

  public ngOnChanges(): void {
    this.parseResponse();
    // Built once per input change rather than in the template, so the cards keep
    // their identity across change detection passes.
    this.promptCards = (this.promptResults ?? []).map((prompt, index) =>
      this.toPromptCard(prompt, index),
    );
  }

  /**
   * Splits the envelope into the parts this component renders:
   *   text_response    → markdown
   *   chart_response   → ECharts
   *   graph_response   → ECharts
   *   diagram_response → a Mermaid diagram, drawn (its source if it cannot be)
   *   image_response   → <img>
   *   artifact_response → an artifact card per page (plus live `artifact` frames)
   * With no envelope, falls back to markdown of `fallbackText`. An envelope
   * with none of these (an object in `text_response.data`, say) is shown as
   * its message, `fallbackText` or its JSON, as the platform's chat does.
   */
  private parseResponse(): void {
    this.textMarkdown = '';
    this.chartOptions = null;
    this.graphOptions = null;
    this.diagramSource = '';
    this.imageSrc = '';
    this.artifactCards = this.mergeArtifacts(this.response?.['artifact_response'], this.liveArtifacts);

    const env = this.response;
    if (!env) {
      this.textMarkdown = this.fallbackText ?? '';
      return;
    }

    const textData = this.nestedString(env, 'text_response', 'data');
    this.textMarkdown = textData ? this.summarizeTextData(textData) : (this.fallbackText ?? '');

    this.chartOptions = this.normalizeEcharts(env['chart_response']);
    this.graphOptions = this.normalizeEcharts(env['graph_response']);
    this.diagramSource = this.nestedString(env, 'diagram_response', 'data');

    const image = env['image_response'];
    if (image && typeof image === 'object') {
      const data = (image as Record<string, unknown>)['data'];
      if (typeof data === 'string') {
        this.imageSrc = this.normalizeImage(data);
      }
    }

    const drawsSomething = !!(
      this.textMarkdown || this.chartOptions || this.graphOptions
      || this.diagramSource || this.imageSrc || this.promptResults
      || this.artifactCards.length
    );
    if (!drawsSomething) {
      this.textMarkdown = envelopeFallbackMarkdown(env, this.fallbackText ?? '');
    }
  }

  /**
   * The envelope's `artifact_response` (authoritative once `done` landed) plus
   * any live frame it does not name yet, latest version per artifact.
   */
  private mergeArtifacts(stored: unknown, live: ArtifactRef[] | null): ArtifactRef[] {
    const byId = new Map<string, ArtifactRef>();
    const add = (item: unknown): void => {
      const ref = item as Partial<ArtifactRef> | null;
      if (!ref || typeof ref.artifact_id !== 'string' || !ref.artifact_id) {
        return;
      }
      const version = Number(ref.version) || 0;
      const current = byId.get(ref.artifact_id);
      if (!current || version >= current.version) {
        byId.set(ref.artifact_id, {
          artifact_id: ref.artifact_id,
          version,
          title: typeof ref.title === 'string' ? ref.title : '',
          expires_at: ref.expires_at ?? null,
        });
      }
    };
    (live ?? []).forEach(add);
    (Array.isArray(stored) ? stored : []).forEach(add);
    return [...byId.values()];
  }

  public openArtifactInNewTab(card: ArtifactRef): void {
    globalThis.open(
      artifactPageUrl(this.router, this.location, card.artifact_id, card.version || undefined),
      '_blank',
      'noopener',
    );
  }

  /**
   * Coerce a chart/graph payload (array, `{ data }` wrapper, or a raw option)
   * into an ECharts option. Placeholder payloads (`{}`, `[]`) return null so an
   * empty reply cannot reserve a blank 320px canvas.
   */
  private normalizeEcharts(value: unknown): EChartsOption | null {
    let v = value;
    if (Array.isArray(v)) {
      v = v[0];
    }
    if (!v || typeof v !== 'object') {
      return null;
    }
    let opt = v as Record<string, unknown>;
    const looksLikeOption = (o: Record<string, unknown>): boolean =>
      'series' in o || 'xAxis' in o || 'yAxis' in o || 'dataset' in o || 'radar' in o || 'graph' in o;
    // Unwrap { format?, data: <option> } when the top level isn't itself an option.
    if (!looksLikeOption(opt) && opt['data'] && typeof opt['data'] === 'object') {
      const inner = opt['data'];
      opt = (Array.isArray(inner) ? inner[0] : inner) as Record<string, unknown>;
    }
    if (!opt || typeof opt !== 'object' || !looksLikeOption(opt)) {
      return null;
    }
    const series = opt['series'];
    if (Array.isArray(series) && series.length === 0 && !('graph' in opt)) {
      return null;
    }
    return this.stripHtmlRenderers(opt) as EChartsOption;
  }

  /**
   * Remove the ECharts option fields that render attacker-supplied strings as
   * HTML (f094).
   *
   * ECharts runs outside Angular's sanitizer, its default tooltip renderMode is
   * 'html', and a STRING `tooltip.formatter` is template-substituted and then
   * innerHTML-inserted with no filtering — a documented XSS vector. String
   * formatters survive a JSON storage round-trip, so a poisoned `chart_response`
   * persisted in the chat store fires for every viewer on every reload.
   *
   * Function-valued formatters are dropped too: they cannot arrive from JSON, so
   * anything present here came from somewhere it should not have.
   */
  private stripHtmlRenderers(node: unknown, depth = 0): unknown {
    if (depth > 12 || !node || typeof node !== 'object') {
      return node;
    }

    if (Array.isArray(node)) {
      return node.map((item) => this.stripHtmlRenderers(item, depth + 1));
    }

    const source = node as Record<string, unknown>;
    const cleaned: Record<string, unknown> = {};
    for (const key of Object.keys(source)) {
      // `formatter` reaches innerHTML; `renderMode` could re-enable HTML mode;
      // the *Formatter variants (axisLabel.formatter, label.formatter, ...)
      // share the same sink.
      if (key === 'formatter' || key.endsWith('Formatter') || key === 'renderMode') {
        continue;
      }
      cleaned[key] = this.stripHtmlRenderers(source[key], depth + 1);
    }

    // Force the safe renderer wherever a tooltip is configured at all.
    const tooltip = cleaned['tooltip'];
    if (tooltip && typeof tooltip === 'object' && !Array.isArray(tooltip)) {
      (tooltip as Record<string, unknown>)['renderMode'] = 'richText';
    }
    return cleaned;
  }

  /**
   * Resolve `image_response.data` to something safe to auto-load (f104).
   *
   * An http(s) string goes straight into `<img [src]>`, which the browser
   * fetches on render with zero clicks — and because the envelope is persisted,
   * a planted URL would beacon from every viewer on every reload, carrying
   * their IP and user-agent. Same-origin paths and inline data: images are
   * unaffected; a remote host has to be one the deployment named in
   * `environment.imageHosts`.
   */
  private normalizeImage(data: string): string {
    const d = (data ?? '').trim();
    if (!d) {
      return '';
    }
    if (d.startsWith('data:image/') || d.startsWith('/')) {
      return d;
    }
    if (d.startsWith('http://') || d.startsWith('https://')) {
      return this.isAllowedImageHost(d) ? d : '';
    }
    return `data:image/png;base64,${d}`;
  }

  /** True when the URL's host is this origin or a configured image host (f104). */
  private isAllowedImageHost(url: string): boolean {
    let host = '';
    try {
      host = new URL(url, globalThis.location.origin).hostname.toLowerCase();
    } catch {
      return false;
    }
    if (!host || host === globalThis.location.hostname.toLowerCase()) {
      return true;
    }

    const allowed = (environment.imageHosts ?? []).map((h) => h.trim().toLowerCase()).filter(Boolean);
    return allowed.some((entry) => host === entry || host.endsWith(`.${entry}`));
  }

  /**
   * A prompt-search reply ships its results as a JSON blob inside
   * `text_response.data`. The cards render it, so the bubble shows the summary
   * line instead of dumping the raw payload as prose.
   */
  private summarizeTextData(data: string): string {
    try {
      const parsed = JSON.parse(data);
      const results = parsed?.results ?? parsed?.prompts;
      if (Array.isArray(results)) {
        const count = results.length;
        return parsed?.message ?? `Found ${count} prompt${count === 1 ? '' : 's'} matching your search.`;
      }
    } catch {
      // Not JSON — plain markdown text.
    }
    return data;
  }

  private nestedString(obj: Record<string, unknown>, firstKey: string, secondKey: string): string {
    const first = obj[firstKey];
    if (!first || typeof first !== 'object') {
      return '';
    }
    const second = (first as Record<string, unknown>)[secondKey];
    return typeof second === 'string' ? second.trim() : '';
  }

  public parseTags(raw: string): string[] {
    try {
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return raw ? raw.split(',').map((t) => t.trim()).filter(Boolean) : [];
    }
  }

  public copyPrompt(text: string): void {
    // Not navigator.clipboard directly: it is undefined in a non-secure context
    // (plain-HTTP LAN builds), where this throws a TypeError synchronously —
    // the .catch() would not even see it. copyTextToClipboard falls back.
    void copyTextToClipboard(text);
  }

  private toPromptCard(prompt: PromptResult, index: number): PromptCard {
    const badges: PromptBadge[] = [];

    if (prompt.category) {
      badges.push({ value: prompt.category, tone: 'info' });
    }
    if (prompt.difficulty) {
      badges.push({ value: prompt.difficulty, tone: 'warning' });
    }
    if (prompt.access_type) {
      badges.push({ value: prompt.access_type, tone: 'success' });
    }

    return {
      id: `${index}-${prompt.title}`,
      prompt,
      badges,
      tags: this.parseTags(prompt.tags),
    };
  }
}
