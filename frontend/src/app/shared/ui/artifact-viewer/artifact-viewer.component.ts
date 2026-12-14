import { Location } from '@angular/common';
import { HttpErrorResponse } from '@angular/common/http';
import {
  booleanAttribute,
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  effect,
  ElementRef,
  inject,
  input,
  output,
  signal,
  untracked,
  viewChild,
} from '@angular/core';
import { DomSanitizer, SafeResourceUrl } from '@angular/platform-browser';
import { Router } from '@angular/router';
import { firstValueFrom, Subscription } from 'rxjs';

import { ArtifactDetail, ArtifactsService, PendingArtifactMessage } from '../../services/artifacts.service';
import { AoButtonComponent } from '../button/button.component';
import { AoChipComponent } from '../chip/chip.component';
import { AoDialogService } from '../dialog/dialog.service';
import { AoIconButtonComponent } from '../icon-button/icon-button.component';
import { AoIconComponent } from '../icon/icon.component';
import { AoSpinnerComponent } from '../spinner/spinner.component';
import { ThemeService } from '../theme/theme.service';
import { ArtifactBridgeHost } from './artifact-bridge-host';

export type ArtifactViewerStatus = 'loading' | 'ready' | 'expired' | 'missing' | 'error';

/** A page's `ui/message`, with the conversation it belongs to. */
export interface ArtifactViewerMessage extends PendingArtifactMessage {
  conversation_key: string;
}

/** The full-page viewer's address (`/app/artifacts/:id?v=n`) with this app's base href in front. */
export function artifactPageUrl(router: Router, location: Location, artifactId: string, version?: number): string {
  const tree = router.createUrlTree(
    ['/app/artifacts', artifactId],
    version === undefined ? {} : { queryParams: { v: version } },
  );
  return location.prepareExternalUrl(router.serializeUrl(tree));
}

/**
 * One interactive HTML artifact in a sandboxed frame (artifacts contract §7).
 *
 * The frame is `sandbox="allow-scripts allow-forms"` and nothing more: never
 * `allow-same-origin`, `allow-popups` or `allow-top-navigation`, never
 * `srcdoc`. Its address carries a render token fetched fresh every time the
 * frame loads a version; the server answers with a CSP `sandbox` header of its
 * own. The page reaches the app only through the bridge host (copied unchanged
 * from AgentOS-Frontend): saved state, captured actions, a confirmed link, and
 * a message the user must still press Send for.
 */
@Component({
  selector: 'app-artifact-viewer',
  standalone: true,
  imports: [AoButtonComponent, AoChipComponent, AoIconButtonComponent, AoIconComponent, AoSpinnerComponent],
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <header class="av__head">
      <h3 class="av__title" [title]="detail()?.title || 'Artifact'">{{ detail()?.title || 'Artifact' }}</h3>
      @if (shownVersion() !== undefined) {
        <ao-chip class="av__version">v{{ shownVersion() }}</ao-chip>
      }
      @if (showOpenInNewTab()) {
        <button
          ao-icon-button
          type="button"
          icon="external-link"
          label="Open in new tab"
          [size]="14"
          [disabled]="!detail()"
          (click)="openInNewTab()"
        ></button>
      }
      @if (closable()) {
        <button ao-icon-button type="button" icon="x" label="Close artifact" [size]="14" (click)="closed.emit()"></button>
      }
    </header>

    <div class="av__body">
      @switch (status()) {
        @case ('loading') {
          <div class="av__state"><ao-spinner [size]="24" label="Loading artifact" /></div>
        }
        @case ('expired') {
          <div class="av__state" role="status">
            <ao-icon name="clock" [size]="20" />
            <strong>This artifact expired</strong>
            <span>Artifacts are kept for a limited time. Ask the agent to create it again.</span>
          </div>
        }
        @case ('missing') {
          <div class="av__state" role="status">
            <ao-icon name="circle-alert" [size]="20" />
            <strong>Artifact not found</strong>
            <span>It was deleted, or you no longer have access to it.</span>
          </div>
        }
        @case ('error') {
          <div class="av__state" role="alert">
            <ao-icon name="circle-alert" [size]="20" />
            <strong>The artifact could not be loaded</strong>
            <button ao-button variant="secondary" size="sm" type="button" (click)="reload()">Retry</button>
          </div>
        }
        @default {}
      }
      @if (renderUrl(); as url) {
        <iframe
          #frame
          class="av__frame"
          sandbox="allow-scripts allow-forms"
          referrerpolicy="no-referrer"
          [title]="detail()?.title || 'Artifact'"
          [src]="url"
        ></iframe>
      }
    </div>
  `,
  styles: `
    :host { display: flex; flex-direction: column; flex: 1 1 auto; min-width: 0; min-height: 0; }
    .av__head { display: flex; flex: none; align-items: center; gap: var(--ao-space-2); padding: var(--ao-space-2) var(--ao-space-3); border-bottom: var(--ao-border-width) solid var(--ao-border-subtle); }
    .av__title { flex: 1 1 auto; min-width: 0; margin: 0; overflow: hidden; color: var(--ao-text-primary); font-size: var(--ao-fs-130); font-weight: var(--ao-fw-650); line-height: var(--ao-lh-140); text-overflow: ellipsis; white-space: nowrap; }
    .av__version { flex: none; }
    .av__body { position: relative; display: flex; flex: 1 1 auto; flex-direction: column; min-height: 0; padding: var(--ao-space-3); background: var(--ao-bg-canvas); }
    .av__state { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: var(--ao-space-2); margin: auto; max-width: 28rem; color: var(--ao-text-muted); font-size: var(--ao-fs-120); line-height: var(--ao-lh-150); text-align: center; }
    .av__state strong { color: var(--ao-text-primary); font-size: var(--ao-fs-130); }
    .av__frame { flex: 1 1 auto; width: 100%; min-height: 360px; border: var(--ao-border-width) solid var(--ao-border-default); border-radius: var(--ao-radius-md); background: var(--ao-bg-surface); }
    @media (forced-colors: active) { .av__frame { border-color: CanvasText; } }
  `,
})
export class ArtifactViewerComponent {
  public readonly artifactId = input.required<string>();
  /** The version to show; the current one when left out. */
  public readonly version = input<number | undefined>(undefined);
  /** The full-page viewer is already the new tab, so it leaves this out. */
  public readonly showOpenInNewTab = input(true, { transform: booleanAttribute });
  public readonly closable = input(false, { transform: booleanAttribute });
  /** The page asked to send a message as the user (`ui/message`). */
  public readonly message = output<ArtifactViewerMessage>();
  /** The artifact's details arrived (title, versions, conversation). */
  public readonly loaded = output<ArtifactDetail>();
  public readonly closed = output<void>();

  public readonly status = signal<ArtifactViewerStatus>('loading');
  public readonly detail = signal<ArtifactDetail | null>(null);
  public readonly shownVersion = signal<number | undefined>(undefined);
  public readonly renderUrl = signal<SafeResourceUrl | null>(null);

  private readonly frame = viewChild<ElementRef<HTMLIFrameElement>>('frame');
  private readonly artifacts = inject(ArtifactsService);
  private readonly sanitizer = inject(DomSanitizer);
  private readonly theme = inject(ThemeService);
  private readonly dialog = inject(AoDialogService);
  private readonly router = inject(Router);
  private readonly location = inject(Location);
  private bridge?: ArtifactBridgeHost;
  private detailRead?: Subscription;
  private tokenRead?: Subscription;

  constructor() {
    effect(() => {
      const id = this.artifactId();
      const version = this.version();
      untracked(() => this.load(id, version));
    });
    effect(() => {
      const theme = this.theme.theme();
      untracked(() => this.bridge?.setTheme(theme));
    });
    inject(DestroyRef).onDestroy(() => {
      this.detailRead?.unsubscribe();
      this.tokenRead?.unsubscribe();
      this.closeBridge();
    });
  }

  public reload(): void {
    this.load(this.artifactId(), this.shownVersion() ?? this.version());
  }

  public openInNewTab(): void {
    globalThis.open(
      artifactPageUrl(this.router, this.location, this.artifactId(), this.shownVersion()),
      '_blank',
      'noopener',
    );
  }

  private load(artifactId: string, version: number | undefined): void {
    this.detailRead?.unsubscribe();
    this.tokenRead?.unsubscribe();
    this.closeBridge();
    this.detail.set(null);
    this.shownVersion.set(undefined);
    this.renderUrl.set(null);
    this.status.set('loading');
    this.detailRead = this.artifacts.get(artifactId).subscribe({
      next: (detail) => {
        this.detail.set(detail);
        this.loaded.emit(detail);
        this.render(version);
      },
      error: (err: unknown) => this.fail(err),
    });
  }

  /** A fresh render token for one version, then a new frame with its own bridge. */
  private render(version: number | undefined): void {
    const detail = this.detail();
    if (!detail) {
      return;
    }
    this.tokenRead?.unsubscribe();
    this.closeBridge();
    this.renderUrl.set(null);
    this.status.set('loading');
    this.tokenRead = this.artifacts.renderToken(detail.artifact_id, version).subscribe({
      next: (token) => {
        const url = this.artifacts.frameUrl(token);
        if (!url) {
          this.status.set('error');
          return;
        }
        const shown = typeof token.version === 'number' ? token.version : version ?? detail.current_version;
        this.shownVersion.set(shown);
        this.openBridge(detail, shown);
        // The only resource URL this app marks trusted: this app's own render
        // route with a token (frameUrl rebuilt it from the token alone). What
        // it loads is confined by the frame sandbox and the server's CSP.
        this.renderUrl.set(this.sanitizer.bypassSecurityTrustResourceUrl(url));
        this.status.set('ready');
      },
      error: (err: unknown) => this.fail(err),
    });
  }

  /** Listening starts before the frame navigates: the page says hello as its first script runs. */
  private openBridge(detail: ArtifactDetail, version: number): void {
    const artifactId = detail.artifact_id;
    this.bridge = new ArtifactBridgeHost({
      frameWindow: () => this.frame()?.nativeElement.contentWindow,
      artifact: { id: artifactId, version, title: detail.title },
      theme: this.theme.theme(),
      locale: document.documentElement.lang || navigator.language || 'en',
      loadState: async () => {
        const state = await firstValueFrom(this.artifacts.getState(artifactId));
        return state?.data ?? null;
      },
      saveState: (data) => {
        this.artifacts.putState(artifactId, data).subscribe({
          error: (err: unknown) => console.warn('Could not keep the artifact state', err),
        });
      },
      sendActions: (shown, events) => {
        this.artifacts.postInteractions(artifactId, shown, events).subscribe({
          error: (err: unknown) => console.warn('Could not record the artifact interactions', err),
        });
      },
      onMessage: ({ text, data }) => {
        this.message.emit({
          artifact_id: artifactId,
          version,
          title: detail.title,
          conversation_key: detail.conversation_key,
          text,
          data,
        });
      },
      onOpenLink: (url) => void this.confirmOpenLink(url),
    });
    this.bridge.start();
  }

  private closeBridge(): void {
    this.bridge?.dispose();
    this.bridge = undefined;
  }

  private async confirmOpenLink(url: string): Promise<void> {
    const confirmed = await this.dialog.confirm({
      title: 'Open link?',
      message: `The page wants to open ${url} in a new tab.`,
      confirmLabel: 'Open',
      cancelLabel: 'Cancel',
    });
    if (confirmed) {
      globalThis.open(url, '_blank', 'noopener,noreferrer');
    }
  }

  private fail(err: unknown): void {
    this.renderUrl.set(null);
    this.closeBridge();
    const status = err instanceof HttpErrorResponse ? err.status : 0;
    this.status.set(status === 410 ? 'expired' : status === 404 ? 'missing' : 'error');
  }
}
