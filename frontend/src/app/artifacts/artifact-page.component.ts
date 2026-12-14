import { ChangeDetectionStrategy, Component, computed, DestroyRef, inject, signal } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { ActivatedRoute } from '@angular/router';
import { map } from 'rxjs';

import { NotificationType, ToastService } from '../shared/components/toast/toast.service';
import { AoButtonComponent } from '../shared/ui/button/button.component';
import { AoIconComponent } from '../shared/ui/icon/icon.component';
import { ArtifactViewerComponent, ArtifactViewerMessage } from '../shared/ui/artifact-viewer/artifact-viewer.component';
import {
  ARTIFACT_ACK_TIMEOUT_MS,
  ArtifactRelayMessage,
  keepPendingArtifactMessage,
  openArtifactChannel,
} from '../shared/utilities/artifact-relay.util';

/**
 * Full-page viewer (`/app/artifacts/:artifactId?v=n`, contract §8). A message
 * the page proposes goes to the chat tab that owns the conversation over
 * BroadcastChannel; with no answer within a second it is kept for that chat
 * and the user is told to open it. Nothing is sent from here.
 */
@Component({
  selector: 'app-artifact-page',
  standalone: true,
  imports: [AoButtonComponent, AoIconComponent, ArtifactViewerComponent],
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    @if (artifactId(); as id) {
      <app-artifact-viewer [artifactId]="id" [version]="version()" [showOpenInNewTab]="false" (message)="relay($event)" />
    }
    @if (pending(); as message) {
      <div class="ap__pending" role="status">
        <ao-icon name="message-square" [size]="16" />
        <span class="ap__text">"{{ message.text }}"</span>
        <span class="ap__hint">{{ pendingHint() }}</span>
        <button ao-button variant="secondary" size="sm" type="button" (click)="pending.set(null)">Dismiss</button>
      </div>
    }
  `,
  styles: `
    :host { display: flex; flex-direction: column; width: 100%; height: 100%; overflow: hidden; background: var(--ao-bg-canvas); color: var(--ao-text-primary); }
    .ap__pending { display: flex; flex: none; align-items: center; gap: var(--ao-space-2); padding: var(--ao-space-2) var(--ao-space-3); border-top: var(--ao-border-width) solid var(--ao-border-subtle); font-size: var(--ao-fs-120); }
    .ap__text { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .ap__hint { flex: none; color: var(--ao-text-muted); }
  `,
})
export class ArtifactPageComponent {
  private readonly route = inject(ActivatedRoute);
  private readonly toast = inject(ToastService);
  private readonly channel = openArtifactChannel();
  private ackTimer: ReturnType<typeof setTimeout> | null = null;
  private waiting: ArtifactRelayMessage | null = null;

  public readonly artifactId = toSignal(this.route.paramMap.pipe(map((p) => p.get('artifactId') ?? '')), { initialValue: '' });
  public readonly version = toSignal(
    this.route.queryParamMap.pipe(map((q) => {
      const v = Number(q.get('v'));
      return Number.isInteger(v) && v > 0 ? v : undefined;
    })),
    { initialValue: undefined },
  );
  public readonly pending = signal<ArtifactRelayMessage | null>(null);
  private readonly delivered = signal(false);
  public readonly pendingHint = computed(() => (this.delivered() ? 'Sent to the chat — press Send there.' : 'Saved — open the chat to send it.'));

  constructor() {
    if (this.channel) {
      this.channel.onmessage = (event: MessageEvent) => {
        const data = event.data as Record<string, unknown> | null;
        if (data?.['type'] === 'artifact-message-ack' && this.waiting && data['artifact_id'] === this.waiting.artifact_id) {
          this.clearAckTimer();
          this.waiting = null;
          this.delivered.set(true);
        }
      };
    }
    inject(DestroyRef).onDestroy(() => {
      this.clearAckTimer();
      this.channel?.close();
    });
  }

  public relay(message: ArtifactViewerMessage): void {
    const relayed: ArtifactRelayMessage = { type: 'artifact-message', ...message };
    this.pending.set(relayed);
    this.delivered.set(false);
    this.clearAckTimer();
    this.waiting = relayed;
    this.channel?.postMessage(relayed);
    this.ackTimer = setTimeout(() => {
      this.ackTimer = null;
      if (this.waiting) {
        keepPendingArtifactMessage(this.waiting);
        this.waiting = null;
        this.toast.showToast(NotificationType.Info, '', 'Saved — open the chat to send it.');
      }
    }, this.channel ? ARTIFACT_ACK_TIMEOUT_MS : 0);
  }

  private clearAckTimer(): void {
    if (this.ackTimer !== null) {
      clearTimeout(this.ackTimer);
      this.ackTimer = null;
    }
  }
}
