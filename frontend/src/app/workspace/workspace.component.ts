import { Component, DestroyRef, NgZone, OnDestroy, OnInit, ViewChild } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { finalize } from 'rxjs';
import { NotificationType } from '../shared/components/toast/toast.service';
import { Router } from '@angular/router';
import { ToastService } from '../shared/components/toast/toast.service';
import { HeaderComponent } from '../shared/components/header/header.component';
import { AoButtonComponent } from '../shared/ui/button/button.component';
import { AoChatShellComponent } from '../shared/ui/chat-shell/chat-shell.component';
import { AoChipComponent } from '../shared/ui/chip/chip.component';
import { AoDialogService } from '../shared/ui/dialog/dialog.service';
import { AoIconButtonComponent } from '../shared/ui/icon-button/icon-button.component';
import { AoIconComponent } from '../shared/ui/icon/icon.component';
import { AoMenuComponent } from '../shared/ui/menu/menu.component';
import { AoMenuItemComponent } from '../shared/ui/menu/menu-item.component';
import { AoMenuTriggerDirective } from '../shared/ui/menu/menu-trigger.directive';
import { AoSpinnerComponent } from '../shared/ui/spinner/spinner.component';
import { AoTooltipDirective } from '../shared/ui/tooltip/tooltip.directive';
import {
  EventChatEntry,
  PromptResult,
  WorkspaceChatItem,
  WorkspaceChatService,
} from '../shared/services/workspace-chat.service';
import { ChatAttachmentsComponent } from '../shared/components/chat-attachments/chat-attachments.component';
import { ChatResponseRendererComponent } from './chat-response-renderer/chat-response-renderer.component';
import { ChatThinkingTodosComponent } from './chat-thinking-todos/chat-thinking-todos.component';
import { AgentLane, TodoItem, ToolCallEntry } from './chat-trace.types';
import { WorkspaceFormDialogComponent } from './workspace-form-dialog/workspace-form-dialog.component';
import { EnvironmentConfig } from '../config';
import { ArtifactRef, ArtifactRefPayload, PendingArtifactMessage } from '../shared/services/artifacts.service';
import { ArtifactViewerComponent, ArtifactViewerMessage } from '../shared/ui/artifact-viewer/artifact-viewer.component';
import {
  ArtifactRelayMessage,
  isArtifactRelayMessage,
  openArtifactChannel,
  takePendingArtifactMessage,
} from '../shared/utilities/artifact-relay.util';
import { environment } from '../../environments/environment';
import { canSendChatMessage } from '../shared/utilities/chat-input.util';
import { copyTextToClipboard } from '../shared/utilities/chat-clipboard.util';
import { ChatUsage, formatChatUsage, parseChatUsage } from '../shared/utilities/chat-usage.util';
import { finalAnswerText } from '../shared/utilities/chat-answer.util';
import { ChatAsk, ChatNotice, askOf, noticesOf, stripAskOptions } from '../shared/utilities/chat-ask.util';
import { applyLaneFrame, laneNodeOf, parseTraceFrames, settleAllLanes, settleAllToolCalls, settleToolCall } from '../shared/utilities/chat-trace.util';

type MessageAuthor = 'user' | 'assistant';

interface WorkspaceMessage {
  id: number;
  author: MessageAuthor;
  /** Plain/markdown fallback text for the bubble. */
  text: string;
  /** Structured multi-part response envelope, rendered by the parts renderer. */
  response?: Record<string, unknown>;
  promptResults?: PromptResult[];
  /** Agent run trace: reasoning text, plan checklist, tools used. */
  thinkingText?: string;
  todos?: TodoItem[];
  toolCalls?: ToolCallEntry[];
  /** Per-agent lanes of a multi-agent run (frames tagged with a `node`). */
  lanes?: AgentLane[];
  /** Tokens still arriving → keeps the thinking card open and caret live. */
  streaming?: boolean;
  /** Token usage of the turn, from the live `usage` frames or the stored trace. */
  usage?: ChatUsage;
  /** HTML artifacts announced by live `artifact` frames (the envelope's `artifact_response` wins once it lands). */
  liveArtifacts?: ArtifactRef[];
  /** The supervisor ended its turn with this question; the next message answers it. */
  ask?: ChatAsk;
  /** Platform warnings about the run (a tool server down, a model fallback, a cut-off answer). */
  notices?: ChatNotice[];
  isError?: boolean;
  timestamp: Date;
}

interface WorkspaceItem {
  id: number;
  name: string;
  description?: string;
  event_id?: string;
  template_id?: string;
  project_id?: string | number;
  is_active?: boolean;
  unreadCount?: number;
}

@Component({
  selector: 'app-workspace',
  standalone: true,
  imports: [
    AoButtonComponent,
    AoChatShellComponent,
    AoChipComponent,
    AoIconButtonComponent,
    AoIconComponent,
    AoMenuComponent,
    AoMenuItemComponent,
    AoMenuTriggerDirective,
    AoSpinnerComponent,
    AoTooltipDirective,
    HeaderComponent,
    ChatAttachmentsComponent,
    ChatResponseRendererComponent,
    ChatThinkingTodosComponent,
    ArtifactViewerComponent,
  ],
  templateUrl: './workspace.component.html',
  styleUrls: ['./workspace.component.scss'],
  // Bound on the host rather than the chat panel so the guard covers the whole
  // surface. app-header is a sibling of <section>, and the fixed header band is
  // a live drop target — a file released there would hit the browser default
  // and navigate the tab away, unmounting the app.
  host: {
    '(dragover)': 'onSurfaceDragOver($event)',
    '(dragleave)': 'onSurfaceDragLeave($event)',
    '(drop)': 'onSurfaceDrop($event)',
  },
})
export class WorkspaceComponent implements OnInit, OnDestroy {
  /** The shell owns the thread's scrolling; this is only used to jump to the newest message after a load. */
  @ViewChild(AoChatShellComponent)
  private readonly chatShell?: AoChatShellComponent;

  @ViewChild(ChatAttachmentsComponent)
  private readonly attachments?: ChatAttachmentsComponent;

  public workspaces: WorkspaceItem[] = [];
  public messages: WorkspaceMessage[] = [];
  public activeWorkspaceId: number | null = null;
  public isRenamingWorkspace = false;
  public messageInput = '';
  public selectedWorkspaceForMenu: WorkspaceItem | null = null;
  public isLoadingWorkspaces = false;
  public isLoadingMessages = false;
  public isCreatingWorkspace = false;
  public isSending = false;
  /** Transport lifecycle for the connection status pill. */
  public connectionState: 'idle' | 'connecting' | 'connected' = 'idle';
  /** id of the message currently showing a hover-copied confirmation. */
  public copiedMessageId: number | null = null;
  /** The HTML artifact shown in the side panel, if any. */
  public activeArtifact: { artifact_id: string; version?: number } | null = null;
  /** A message an artifact page proposed, waiting for the user's Send or Discard. */
  public pendingArtifactMessage: PendingArtifactMessage | null = null;
  /** Full-page viewers in other tabs hand their page's messages to this chat (contract §8). */
  private artifactChannel: BroadcastChannel | null = null;

  /**
   * No fallback on purpose. The id is written at login from the deployment's
   * metadata, so if it is missing something upstream failed — defaulting to a
   * hardcoded project would silently read and write another project's
   * workspaces, which is worse than failing visibly. Delegated to
   * EnvironmentConfig so the storage key lives in one place.
   */
  public get projectId(): string {
    return EnvironmentConfig.PROJECT_ID;
  }
  /** True while any attachment upload is in flight (from app-chat-attachments). */
  public isUploadingAttachments = false;

  /**
   * Attachments need the chat-files routes, which the standalone backend does
   * not serve yet. Off, the strip and the attach button are not rendered and no
   * session_key is sent, so the composer behaves exactly like the old app's.
   */
  public readonly attachmentsEnabled = environment.chatAttachmentsEnabled;

  /** Attach-button state, read here because the strip lives in its own @if block. */
  public get canAttachFiles(): boolean {
    return this.attachments?.canAttach ?? false;
  }

  public get attachmentsFull(): boolean {
    return this.attachments?.isFull ?? false;
  }

  public openAttachmentPicker(): void {
    this.attachments?.openPicker();
  }

  private readonly scopeKeyByWorkspace = new Map<number, string>();

  private messageIdCounter = 0;
  private sseAbortController: AbortController | null = null;
  private connectedEventId: string | null = null;
  private activeRequestMessageId: string | null = null;
  public streamingAssistantMessageId: number | null = null;
  private streamingThinking = '';
  private streamingTodos?: TodoItem[];
  private streamingToolCalls: ToolCallEntry[] = [];
  private streamingLanes: AgentLane[] = [];
  private streamingUsage: ChatUsage | null = null;
  /** The turn's `token` frames. Never shown live; the fallback for a reply with no text. */
  private streamedText = '';
  /** The turn's `ask` frame, applied to the reply when `done` lands. */
  private streamingAsk: ChatAsk | undefined;
  private toolIdCounter = 0;
  /** After a user Stop, ignore the cancelled turn's trailing SSE events. */
  private runStopped = false;
  private typeTimer: ReturnType<typeof setInterval> | null = null;
  private copiedResetTimer: ReturnType<typeof setTimeout> | null = null;
  private launchBootstrapTimer: ReturnType<typeof setTimeout> | null = null;
  /** Safety net for the send→SSE race (see armSendWatchdog). */
  private sendWatchdogTimer: ReturnType<typeof setTimeout> | null = null;

  /** How long a send may receive ZERO stream frames before we reconcile via history. */
  private static readonly SEND_WATCHDOG_MS = 45000;

  /** Envelope keys that mark a payload as carrying the final response. */
  private static readonly RESPONSE_PART_KEYS = [
    'text_response',
    'chart_response',
    'graph_response',
    'diagram_response',
    'image_response',
  ];

  /** The subset the renderer draws rather than writes. */
  private static readonly VISUAL_PART_KEYS = [
    'chart_response',
    'graph_response',
    'diagram_response',
    'image_response',
  ];

  /** Verbose SSE diagnostics (dev builds only) — look for '[chat-sse]' lines in the console. */
  private static readonly SSE_DEBUG = !environment.production;

  private sseDebug(...args: unknown[]): void {
    if (WorkspaceComponent.SSE_DEBUG) {
      // eslint-disable-next-line no-console
      console.log('[chat-sse]', ...args);
    }
  }

  constructor(
    private readonly workspaceChatService: WorkspaceChatService,
    private readonly toastService: ToastService,
    private readonly dialogService: AoDialogService,
    private readonly router: Router,
    private readonly ngZone: NgZone,
    private readonly destroyRef: DestroyRef,
  ) {}

  public ngOnInit(): void {
    this.artifactChannel = openArtifactChannel();
    if (this.artifactChannel) {
      this.artifactChannel.onmessage = (event: MessageEvent) => {
        this.ngZone.run(() => this.onRelayedArtifactMessage(event.data));
      };
    }
    if (this.isLaunchBootstrapPending()) {
      this.waitForLaunchBootstrap();
      return;
    }
    this.loadWorkspaces();
  }

  public ngOnDestroy(): void {
    this.artifactChannel?.close();
    this.artifactChannel = null;
    this.closeSseConnection();
    this.stopTypewriter();
    if (this.copiedResetTimer !== null) {
      clearTimeout(this.copiedResetTimer);
      this.copiedResetTimer = null;
    }
    if (this.launchBootstrapTimer !== null) {
      clearTimeout(this.launchBootstrapTimer);
      this.launchBootstrapTimer = null;
    }
  }

  /** Status pill in the toolbar: Connecting while sending, else transport state. */
  /**
   * The pill reports the TRANSPORT, not the run. `isSending` used to win, so a
   * live stream read "Connecting…" for the whole turn and only flipped to
   * "Ready" once the answer landed — the opposite of what it means. A connected
   * stream is Ready even mid-run; `isSending` only explains the gap before the
   * subscription is established.
   */
  public get connectionStatus(): 'connected' | 'connecting' | 'idle' {
    if (this.connectionState === 'connected') {
      return 'connected';
    }
    if (this.connectionState === 'connecting' || this.isSending) {
      return 'connecting';
    }
    return 'idle';
  }

  public get activeWorkspace(): WorkspaceItem | null {
    if (this.activeWorkspaceId == null) {
      return null;
    }
    return this.workspaces.find((workspace) => workspace.id === this.activeWorkspaceId) ?? null;
  }

  /**
   * Attachment scope for the active workspace — files are uploaded under this
   * key and the run backend joins on it.
   *
   * Prefers the event id, which is stable across reloads. A workspace has no
   * event until its first message (the backend mints it on send), so a fresh
   * one falls back to a generated session key.
   *
   * Once a workspace has been given a key it keeps it — the key is persisted,
   * not re-derived. Re-deriving would silently switch a workspace that was
   * first composed against a generated key over to `e<eventId>` after a
   * reload, orphaning every file already uploaded under the old key.
   *
   * Cached in memory too so the value is identity-stable across change
   * detection; a new string each pass would make the child clear and re-list.
   */
  public get attachmentScopeKey(): string {
    const workspace = this.activeWorkspace;

    if (!workspace) {
      return '';
    }

    const cached = this.scopeKeyByWorkspace.get(workspace.id);
    if (cached) {
      return cached;
    }

    const key = this.resolveScopeKey(workspace);
    this.scopeKeyByWorkspace.set(workspace.id, key);

    return key;
  }

  public selectWorkspace(workspaceId: number): void {
    if (workspaceId !== this.activeWorkspaceId) {
      // A page and its proposed message belong to the conversation they came from.
      this.activeArtifact = null;
      this.pendingArtifactMessage = null;
    }
    this.activeWorkspaceId = workspaceId;
    this.loadMessagesForActiveWorkspace();
    this.refreshSseConnectionForActiveWorkspace();
  }

  public openCreateWorkspaceDialog(): void {
    if (this.isCreatingWorkspace) {
      return;
    }

    void this.dialogService.open(WorkspaceFormDialogComponent, (dialog) => {
      dialog.heading = 'Create workspace';
      dialog.confirmLabel = 'Create';
      dialog.busyLabel = 'Creating...';
      dialog.save = (name, description) => this.createWorkspace(name, description);
    });
  }

  /** Creates the workspace and makes it the active one. Resolves true when it was created. */
  public createWorkspace(rawName: string, rawDescription: string): Promise<boolean> {
    const name = rawName.trim();
    const templateId =
      sessionStorage.getItem('template_id') ||
      this.activeWorkspace?.template_id ||
      '';

    if (!name) {
      this.toastService.showToast(NotificationType.Warning, '', 'Workspace name is required.');
      return Promise.resolve(false);
    }

    if (!templateId) {
      this.toastService.showToast(NotificationType.Warning, '', 'Template metadata is required to create a workspace.');
      return Promise.resolve(false);
    }

    this.isCreatingWorkspace = true;
    return new Promise<boolean>((resolve) => {
      this.workspaceChatService.createWorkspace({
        name,
        description: rawDescription.trim() || name,
        project_id: this.projectId,
        template_id: templateId,
      }).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
        next: (response) => {
          const created = response?.data;
          if (created) {
            this.workspaces = [...this.workspaces, this.mapWorkspace(created)];
            this.activeWorkspaceId = created.id;
            this.loadMessagesForActiveWorkspace();
            this.toastService.showToast(NotificationType.Success, '', `Created ${created.name}`);
          }
          this.isCreatingWorkspace = false;
          resolve(!!created);
        },
        error: (error) => {
          this.isCreatingWorkspace = false;
          this.toastService.showToast(NotificationType.Error, '', error?.error?.message ?? 'Failed to create workspace.');
          resolve(false);
        },
      });
    });
  }

  /** The tab's actions menu: its trigger records which workspace the menu is for. */
  public onWorkspaceMenuAction(action: 'edit' | 'delete'): void {
    const workspace = this.selectedWorkspaceForMenu;

    if (!workspace) {
      return;
    }

    if (action === 'edit') {
      this.startRename(workspace);
    } else {
      this.deleteWorkspace(workspace.id);
    }
  }

  /** Never let the user delete their last workspace. */
  public get deleteDisabled(): boolean {
    return this.workspaces.length === 1;
  }

  /** The unread count, or nothing when there are none. */
  public workspaceBadgeValue(workspace: WorkspaceItem): string {
    const unread = workspace.unreadCount || 0;

    return unread > 0 ? String(unread) : '';
  }

  public startRename(workspace: WorkspaceItem | null): void {
    if (!workspace || this.isRenamingWorkspace) {
      return;
    }

    void this.dialogService.open(WorkspaceFormDialogComponent, (dialog) => {
      dialog.heading = 'Edit workspace';
      dialog.confirmLabel = 'Save';
      dialog.busyLabel = 'Saving...';
      dialog.initial = { name: workspace.name, description: workspace.description ?? '' };
      dialog.save = (name, description) => this.saveRename(workspace, name, description);
    });
  }

  /** Renames the workspace. Resolves true when the change was saved. */
  public saveRename(workspace: WorkspaceItem, rawName: string, rawDescription: string): Promise<boolean> {
    const trimmedName = rawName.trim();
    if (!trimmedName.length) {
      this.toastService.showToast(NotificationType.Warning, '', 'Workspace name is required.');
      return Promise.resolve(false);
    }

    this.isRenamingWorkspace = true;
    return new Promise<boolean>((resolve) => {
      this.workspaceChatService.updateWorkspace(workspace.id, {
        name: trimmedName,
        description: rawDescription.trim() || trimmedName,
        is_active: workspace.is_active ?? true,
      }).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
        next: () => {
          workspace.name = trimmedName;
          workspace.description = rawDescription.trim() || trimmedName;
          this.isRenamingWorkspace = false;
          this.toastService.showToast(NotificationType.Success, '', 'Workspace updated.');
          resolve(true);
        },
        error: (error) => {
          this.isRenamingWorkspace = false;
          this.toastService.showToast(NotificationType.Error, '', error?.error?.message ?? 'Failed to update workspace.');
          resolve(false);
        },
      });
    });
  }

  public onSurfaceDragOver(event: DragEvent): void {
    this.attachments?.onDragOver(event);
  }

  public onSurfaceDragLeave(event: DragEvent): void {
    this.attachments?.onDragLeave(event);
  }

  public onSurfaceDrop(event: DragEvent): void {
    this.attachments?.onDrop(event);
  }

  public deleteWorkspace(workspaceId: number): void {
    if (this.workspaces.length === 1) {
      this.toastService.showToast(NotificationType.Warning, '', 'Cannot delete the last workspace.');
      return;
    }

    this.workspaceChatService.deleteWorkspace(workspaceId).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: () => {
        this.workspaces = this.workspaces.filter((workspace) => workspace.id !== workspaceId);
        this.forgetScopeKey(workspaceId);
        if (this.activeWorkspaceId === workspaceId) {
          this.activeWorkspaceId = this.workspaces.length ? this.workspaces[0].id : null;
        }
        this.loadMessagesForActiveWorkspace();
        this.toastService.showToast(NotificationType.Success, '', 'Workspace deleted.');
      },
      error: (error) => {
        this.toastService.showToast(NotificationType.Error, '', error?.error?.message ?? 'Failed to delete workspace.');
      },
    });
  }

  public sendMessage(fromArtifact?: PendingArtifactMessage): void {
    const text = (fromArtifact ? fromArtifact.text : this.messageInput).trim();
    const workspace = this.activeWorkspace;
    const artifactRef: ArtifactRefPayload | undefined = fromArtifact
      ? { artifact_id: fromArtifact.artifact_id, version: fromArtifact.version, data: fromArtifact.data ?? {} }
      : undefined;
    // event_id may be null for a new workspace — backend creates it on first POST
    if (!text) {
      return;
    }
    if (!workspace) {
      // Nothing open yet (a first visit, a fresh database): the question starts
      // a conversation of its own, then goes out. A page's message belongs to the
      // conversation it came from, so it never starts one.
      if (!fromArtifact) {
        this.startConversationWith(text);
      }
      return;
    }

    this.stopTypewriter();
    this.messages.push({
      id: this.nextMessageId(),
      author: 'user',
      text,
      timestamp: new Date(),
    });

    if (fromArtifact) {
      this.pendingArtifactMessage = null;
    } else {
      this.messageInput = '';
    }
    this.isSending = true;
    this.runStopped = false;
    this.activeRequestMessageId = null;
    this.streamingAssistantMessageId = null;

    // Open (or verify) the stream BEFORE posting when we already have an event_id,
    // so the agent's frames can't be published before we're subscribed — the
    // backend stream is fire-and-forget pub/sub with no replay. refreshSse is a
    // no-op when a live connection already exists, and reconnects a dead one.
    if (workspace.event_id) {
      this.refreshSseConnectionForActiveWorkspace(true);
    }
    this.armSendWatchdog();

    this.workspaceChatService.sendWorkspaceChat({
      template_id: workspace.template_id || sessionStorage.getItem('template_id') || undefined,
      event_id: workspace.event_id || null,
      project_id: this.projectId,
      user_id: this.userId,
      query: text,
      workspace_id: workspace.id,
      category_id: null,
      // Attachment scope: the backend resolves chat-files for this key.
      session_key: this.attachmentsEnabled ? this.attachmentScopeKey || undefined : undefined,
      artifact_ref: artifactRef,
    }).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (response) => {
        const status = String(response?.status ?? '').toLowerCase();
        if (status && status !== 'success') {
          this.handleSendFailure(response?.message ?? 'Failed to send message.');
          return;
        }

        this.activeRequestMessageId = response?.data?.message_id ? String(response.data.message_id) : null;
        this.sseDebug('send accepted', 'message_id:', this.activeRequestMessageId,
          'event_id:', response?.data?.event_id ?? response?.event_id);
        // API returns event_id under data.event_id; keep top-level fallback for compatibility
        const returnedEventId: number | string | undefined = response?.data?.event_id ?? response?.event_id;
        if (returnedEventId != null && !workspace.event_id) {
          this.patchWorkspaceEventId(workspace.id, String(returnedEventId));
          // Preserve isSending/activeRequestMessageId when opening SSE mid-send
          this.refreshSseConnectionForActiveWorkspace(true);
        }
      },
      error: (error) => {
        this.handleSendFailure(this.sendFailureText(error));
      },
    });
  }

  /**
   * What a refused turn said. FastAPI answers under `detail`: a string, or -
   * since the platform's access gate - an object whose `message` names the
   * datasources the user must request access to. Reading `message` at the top
   * level only showed the fallback for every refusal.
   */
  private sendFailureText(error: unknown): string {
    const body = (error as { error?: { detail?: unknown; message?: unknown } } | undefined)?.error;
    const detail = body?.detail;
    if (typeof detail === 'string' && detail.trim()) { return detail; }
    if (detail && typeof detail === 'object') {
      const message = (detail as { message?: unknown }).message;
      if (typeof message === 'string' && message.trim()) { return message; }
    }
    if (typeof body?.message === 'string' && body.message.trim()) { return body.message; }
    return 'Failed to send message.';
  }

  public get isSendDisabled(): boolean {
    // Block while uploading: the backend resolves attachments at run time, so a
    // message sent mid-upload would run without the file still in flight. No
    // conversation open is not a reason: sending starts one (sendMessage).
    return (
      this.isUploadingAttachments ||
      this.isCreatingWorkspace ||
      !canSendChatMessage(this.messageInput, this.isSending)
    );
  }

  /**
   * Sending with no conversation open: create one, named after the question,
   * make it the open one and send the question in it. The typed text stays in
   * the box if the conversation cannot be created.
   */
  private startConversationWith(text: string): void {
    const templateId = sessionStorage.getItem('template_id') || '';
    if (this.isCreatingWorkspace) {
      return;
    }
    if (!templateId) {
      this.toastService.showToast(NotificationType.Warning, '', 'Template metadata is required to start a conversation.');
      return;
    }
    const name = text.replace(/\s+/g, ' ').trim().slice(0, 80);
    this.isCreatingWorkspace = true;
    this.workspaceChatService.createWorkspace({
      name,
      description: name,
      project_id: this.projectId,
      template_id: templateId,
    }).pipe(takeUntilDestroyed(this.destroyRef), finalize(() => { this.isCreatingWorkspace = false; })).subscribe({
      next: (response) => {
        const created = response?.data;
        if (!created) {
          this.toastService.showToast(NotificationType.Error, '', 'Failed to start a conversation.');
          return;
        }
        this.workspaces = [...this.workspaces, this.mapWorkspace(created)];
        // A new conversation has no history to load and no stream to open yet:
        // the first send opens it (sendMessage).
        this.activeWorkspaceId = created.id;
        this.activeArtifact = null;
        this.pendingArtifactMessage = null;
        this.messages = [];
        this.messageInput = text;
        this.isCreatingWorkspace = false;
        this.sendMessage();
      },
      error: (error) => {
        this.toastService.showToast(NotificationType.Error, '', error?.error?.message ?? 'Failed to start a conversation.');
      },
    });
  }

  /**
   * Returns the key this workspace has already been using, or mints and stores
   * one. Persisted in sessionStorage so a reload cannot re-derive a different
   * key for a workspace whose files were uploaded under a generated one.
   */
  private resolveScopeKey(workspace: WorkspaceItem): string {
    const storageKey = `chatScopeKey:${workspace.id}`;

    try {
      const stored = sessionStorage.getItem(storageKey);
      if (stored) {
        return stored;
      }
    } catch {
      // Storage unavailable (private mode) — fall through and mint in memory.
    }

    const key = workspace.event_id
      ? `e${workspace.event_id}`
      : `ws${workspace.id}-${this.randomScopeSuffix()}`;

    try {
      sessionStorage.setItem(storageKey, key);
    } catch {
      // Best effort: the in-memory cache still keeps it stable for this load.
    }

    return key;
  }

  /** Drops a deleted workspace's key so stored scopes don't accumulate. */
  private forgetScopeKey(workspaceId: number): void {
    this.scopeKeyByWorkspace.delete(workspaceId);

    try {
      sessionStorage.removeItem(`chatScopeKey:${workspaceId}`);
    } catch {
      // Nothing to clean up if storage is unavailable.
    }
  }

  /** crypto.randomUUID needs a secure context, which the LAN host is not. */
  private randomScopeSuffix(): string {
    const webCrypto = globalThis.crypto;

    if (webCrypto && typeof webCrypto.randomUUID === 'function') {
      return webCrypto.randomUUID();
    }

    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  }

  public formatTimestamp(timestamp: Date): string {
    return timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  /**
   * An agent bubble that is still waiting on its answer.
   *
   * Deliberately blind to the trace: reasoning, plan and tool rows say the run
   * is progressing, not that the answer has arrived. Treating them as content
   * dropped the skeleton on the first `thinking` frame and left an empty answer
   * area for the rest of the run. Tokens are not rendered, so `text` stays
   * empty until `done` — which is exactly when the skeleton should give way.
   */
  public isAwaitingResponse(message: WorkspaceMessage): boolean {
    return !!message.streaming
      && !message.text
      && !message.response
      && !message.promptResults;
  }

  public hasTrace(message: WorkspaceMessage): boolean {
    return !!message.thinkingText
      || !!(message.todos && message.todos.length)
      || !!(message.toolCalls && message.toolCalls.length)
      || !!(message.lanes && message.lanes.length);
  }

  private loadWorkspaces(): void {
    this.isLoadingWorkspaces = true;
    // finalize() guarantees the spinner clears on success, error, OR a throw
    // while handling the response — otherwise an exception in next() strands
    // the flag and leaves the UI stuck on "Loading workspaces…" with a 200.
    this.workspaceChatService.listWorkspaces(this.projectId, 25, 0)
      .pipe(takeUntilDestroyed(this.destroyRef), finalize(() => { this.isLoadingWorkspaces = false; }))
      .subscribe({
        next: (response) => {
          try {
            this.workspaces = (Array.isArray(response?.data) ? response.data : [])
              .map((workspace) => this.mapWorkspace(workspace));
          } catch (err) {
            console.error('Failed to map workspaces', err);
            this.toastService.showToast(NotificationType.Error, '', 'Failed to read workspaces response.');
            this.workspaces = [];
          }

          if (!this.workspaces.length) {
            this.activeWorkspaceId = null;
            this.messages = [];
            return;
          }

          if (!this.activeWorkspaceId || !this.workspaces.some((workspace) => workspace.id === this.activeWorkspaceId)) {
            this.activeWorkspaceId = this.workspaces[0].id;
          }

          // Sequence: only after the workspace list is in place do we fetch the
          // active thread's history + open its stream. loadMessagesForActiveWorkspace
          // opens the SSE connection itself, so no separate refresh is needed here.
          this.loadMessagesForActiveWorkspace();
        },
        error: (error) => {
          this.toastService.showToast(NotificationType.Error, '', error?.error?.message ?? 'Failed to load workspaces.');
        },
      });
  }

  private get userId(): string {
    return sessionStorage.getItem('user_id') ?? 'user';
  }

  private isLaunchBootstrapPending(): boolean {
    const params = new URLSearchParams(globalThis.location.search);
    return params.has('agentos_launch_code') && (
      !sessionStorage.getItem('loginToken') ||
      !sessionStorage.getItem('user_id')
    );
  }

  private waitForLaunchBootstrap(attempt = 0): void {
    if (sessionStorage.getItem('loginToken') && sessionStorage.getItem('user_id')) {
      this.loadWorkspaces();
      return;
    }

    if (attempt >= 50) {
      this.toastService.showToast(
        NotificationType.Error,
        '',
        'Failed to initialize launch session.',
      );
      this.router.navigateByUrl('/login');
      return;
    }

    // Tracked so ngOnDestroy can cancel it: an un-cleared chain kept polling
    // after the user navigated away and could route a departed user to /login
    // seconds later.
    this.launchBootstrapTimer = setTimeout(
      () => this.waitForLaunchBootstrap(attempt + 1),
      100,
    );
  }

  private loadMessagesForActiveWorkspace(clearSending = false): void {
    const workspace = this.activeWorkspace;
    this.isLoadingMessages = true;
    if (!workspace?.event_id) {
      // New workspace with no messages yet — show empty state briefly then clear
      setTimeout(() => {
        this.messages = [];
        this.isLoadingMessages = false;
        this.closeSseConnection();
        if (clearSending) this.isSending = false;
      }, 0);
      return;
    }
    this.refreshSseConnectionForActiveWorkspace();
    this.doFetchMessages(workspace.event_id, clearSending);
  }

  private patchWorkspaceEventId(workspaceId: number, eventId: string): void {
    const idx = this.workspaces.findIndex((w) => w.id === workspaceId);
    if (idx < 0) return;
    this.workspaces = [
      ...this.workspaces.slice(0, idx),
      { ...this.workspaces[idx], event_id: eventId },
      ...this.workspaces.slice(idx + 1),
    ];
  }

  private doFetchMessages(eventId: string, clearSending: boolean): void {
    // finalize() guarantees "Loading chat history…" always clears, even if
    // mapping a chat entry throws — a stranded flag here is the classic
    // "API succeeded but the panel is stuck loading" symptom.
    this.workspaceChatService.listEventChats(eventId, 25, 0)
      .pipe(takeUntilDestroyed(this.destroyRef), finalize(() => { this.isLoadingMessages = false; }))
      .subscribe({
        next: (response) => {
          try {
            this.messages = (Array.isArray(response?.data) ? response.data : [])
              .map((entry) => this.mapEventChat(entry))
              .sort((a, b) => a.timestamp.getTime() - b.timestamp.getTime());
          } catch (err) {
            console.error('Failed to map chat history', err);
            this.toastService.showToast(NotificationType.Error, '', 'Failed to read chat history.');
          }
          if (clearSending) this.isSending = false;
          // A page message kept by a full-page viewer while this chat was closed.
          const kept = takePendingArtifactMessage(eventId);
          if (kept && this.activeWorkspace?.event_id === eventId) {
            this.pendingArtifactMessage = WorkspaceComponent.pendingFrom(kept);
          }
          // A freshly loaded thread jumps to the newest message, once it has rendered.
          setTimeout(() => this.chatShell?.jumpToLatest());
        },
        error: () => {
          this.isSending = false;
        },
      });
  }

  private refreshSseConnectionForActiveWorkspace(preserveStreamingState = false): void {
    const eventId = this.activeWorkspace?.event_id;
    if (!eventId) {
      this.closeSseConnection();
      return;
    }

    if (this.sseAbortController && this.connectedEventId === eventId) {
      return;
    }

    this.closeSseConnection(!preserveStreamingState);
    this.openSseConnection(eventId);
  }

  private openSseConnection(eventId: string): void {
    const streamUrl = this.workspaceChatService.getWorkspaceSseUrl(eventId);
    const loginToken = sessionStorage.getItem('loginToken');
    const csrfToken = sessionStorage.getItem('csrfToken');

    const headers: Record<string, string> = { 'Accept': 'text/event-stream', 'Cache-Control': 'no-cache' };
    if (loginToken) {
      headers['login-token'] = loginToken;
      headers['Authorization'] = `Bearer ${loginToken}`;
    }
    if (csrfToken) {
      headers['x-csrf-token'] = csrfToken;
    }

    const controller = new AbortController();
    this.sseAbortController = controller;
    this.connectedEventId = eventId;
    this.runStopped = false;
    this.ngZone.run(() => (this.connectionState = 'connecting'));

    this.sseDebug('opening stream', streamUrl);
    fetch(streamUrl, { method: 'GET', headers, credentials: 'include', signal: controller.signal })
      .then((response) => {
        this.sseDebug('stream response', response.status, 'ok:', response.ok, 'hasBody:', !!response.body);
        if (response.status === 401) {
          this.ngZone.run(() => this.handleSseUnauthorized());
          return;
        }
        if (!response.ok || !response.body) {
          this.ngZone.run(() => this.releaseSseConnection(controller));
          return;
        }
        this.ngZone.run(() => (this.connectionState = 'connected'));
        this.readSseStream(response.body.getReader(), controller);
      })
      .catch((err) => {
        this.sseDebug('stream fetch failed', err?.name, err?.message);
        this.ngZone.run(() => this.releaseSseConnection(controller));
      });
  }

  /**
   * Clears the subscription bookkeeping for a dead stream so the next
   * refreshSseConnectionForActiveWorkspace opens a fresh one.
   *
   * Without this, a failed or non-OK fetch left `sseAbortController` and
   * `connectedEventId` set — refresh saw them, believed it was still
   * subscribed, and never reconnected, so every later turn stalled until the
   * 45s watchdog. Guarded by controller identity so a stale failure cannot
   * clobber a connection that has since been reopened.
   */
  private releaseSseConnection(controller: AbortController): void {
    if (this.sseAbortController === controller) {
      this.sseAbortController = null;
      this.connectedEventId = null;
    }
    this.connectionState = 'idle';
  }

  private readSseStream(reader: ReadableStreamDefaultReader<Uint8Array>, controller: AbortController): void {
    const decoder = new TextDecoder();
    let buffer = '';

    const pump = (): void => {
      reader.read().then(({ done, value }) => {
        if (done) {
          this.sseDebug('stream ended (reader done)');
          // Server closed the stream (e.g. idle timeout). Clear the connection
          // state so refreshSseConnectionForActiveWorkspace reconnects instead
          // of assuming we're still subscribed. Guard by controller identity so
          // a stale reader can't clobber a connection we've since reopened.
          this.ngZone.run(() => {
            if (this.sseAbortController === controller) {
              this.sseAbortController = null;
              this.connectedEventId = null;
              this.connectionState = 'idle';
            }
          });
          return;
        }
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() ?? '';
        for (const block of blocks) {
          this.dispatchSseBlock(block);
        }
        pump();
      }).catch((err) => {
        this.sseDebug('stream read error/aborted', err?.name);
        // Same leak as the fetch failure path: a mid-stream error must release
        // the subscription or nothing will ever reconnect.
        this.ngZone.run(() => this.releaseSseConnection(controller));
      });
    };
    pump();
  }

  private dispatchSseBlock(block: string): void {
    let eventType = 'message';
    // Per the SSE spec a payload may span multiple `data:` lines — accumulate
    // them (joined with \n) instead of keeping only the last one, or a
    // multi-line JSON envelope never parses and the turn hangs on the skeleton.
    const dataLines: string[] = [];
    for (const rawLine of block.split('\n')) {
      const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
      if (line.startsWith('event:')) {
        eventType = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).replace(/^ /, ''));
      }
    }
    const data = dataLines.join('\n').trim();
    if (!data) return;
    if (eventType !== 'token') {
      this.sseDebug('frame', eventType, data.length > 160 ? `${data.slice(0, 160)}…` : data);
    }
    const syntheticEvent = { data } as MessageEvent;
    this.ngZone.run(() => {
      // Drop the cancelled turn's trailing events after a user Stop.
      if (this.runStopped) {
        this.sseDebug('frame dropped: runStopped', eventType);
        return;
      }
      // A real frame means the stream is live — push the watchdog out so it only
      // ever fires on total silence (a missed/dead stream).
      if (this.isSending) {
        this.armSendWatchdog();
      }
      // `token` frames are collected but never rendered live. A workflow run
      // streams every agent in the chain into one token stream, so the tokens
      // are working-out rather than the answer — rendering them put raw
      // intermediate text in the bubble and left the real reply from `done`
      // looking like it never came. The bubble stays on the skeleton until
      // `done` delivers the envelope; the thinking / plan / tool rows report
      // progress meanwhile. The collected tokens are shown only when `done`
      // carries no text, as the platform's workflow chat does.
      if (eventType === 'token') this.handleSseToken(syntheticEvent);
      else if (eventType === 'thinking') this.handleSseTrace(syntheticEvent, 'thinking');
      else if (eventType === 'todo') this.handleSseTrace(syntheticEvent, 'todo');
      else if (eventType === 'tool_start') this.handleSseTrace(syntheticEvent, 'tool_start');
      else if (eventType === 'tool_end') this.handleSseTrace(syntheticEvent, 'tool_end');
      else if (eventType === 'usage') this.handleSseUsage(syntheticEvent);
      else if (eventType === 'artifact') this.handleSseArtifact(syntheticEvent);
      else if (eventType === 'ask') this.handleSseAsk(syntheticEvent);
      else if (eventType === 'done') this.handleSseDone(syntheticEvent);
      else if (eventType === 'error') this.handleSseErrorEvent(syntheticEvent);
      else this.sseDebug('frame ignored: unhandled event type', eventType);
    });
  }

  private handleSseUnauthorized(): void {
    this.closeSseConnection();
    sessionStorage.clear();
    this.router.navigateByUrl('/login');
  }

  private closeSseConnection(resetStreaming = true): void {
    this.sseAbortController?.abort();
    this.sseAbortController = null;
    this.connectedEventId = null;
    this.connectionState = 'idle';
    if (resetStreaming) {
      this.resetStreamingState();
    }
  }

  private handleSendFailure(message: string): void {
    this.resetStreamingState();

    this.messages = [
      ...this.messages,
      {
        id: this.nextMessageId(),
        author: 'assistant',
        text: `⚠ ${message}`,
        isError: true,
        timestamp: new Date(),
      },
    ];

    this.toastService.showToast(NotificationType.Error, '', message);
  }

  private resetStreamingState(): void {
    this.clearSendWatchdog();
    this.isSending = false;
    this.activeRequestMessageId = null;
    this.streamingAssistantMessageId = null;
    this.streamingThinking = '';
    this.streamingTodos = undefined;
    this.streamingToolCalls = [];
    this.streamingLanes = [];
    this.streamingUsage = null;
    this.streamedText = '';
    this.streamingAsk = undefined;
  }

  /**
   * Guard against the send→SSE race: the POST kicks off the agent run, but the
   * SSE stream is a separate fire-and-forget Redis pub/sub with no replay. If we
   * subscribe a hair too late (first message on a brand-new event) or the stream
   * had silently died, the `done` frame can be missed and `isSending` would hang
   * forever. If NO frame arrives for the whole window, reconcile by reloading the
   * persisted thread (which holds the completed answer) and drop the spinner.
   * Re-armed on every received frame, and it only acts when nothing streamed at
   * all — so a live run (even a long, quiet tool call) never trips it.
   */
  private armSendWatchdog(): void {
    this.clearSendWatchdog();
    this.sendWatchdogTimer = setTimeout(() => {
      this.sendWatchdogTimer = null;
      if (!this.isSending || this.runStopped) {
        return;
      }
      // A bubble was opened by a trace frame → the connection is alive; let it
      // finish naturally.
      if (this.streamingAssistantMessageId != null) {
        return;
      }
      const eventId = this.activeWorkspace?.event_id;
      this.sseDebug('send watchdog fired — reconciling via history', 'eventId:', eventId);
      // Ignore any very-late trailing frame from this turn so the reload can't be
      // duplicated. Reset on the next send / stream (re)open.
      this.runStopped = true;
      if (eventId) {
        // Reload the thread; the persisted assistant reply appears and
        // doFetchMessages(clearSending=true) drops the spinner.
        this.doFetchMessages(eventId, true);
      } else {
        this.resetStreamingState();
      }
    }, WorkspaceComponent.SEND_WATCHDOG_MS);
  }

  private clearSendWatchdog(): void {
    if (this.sendWatchdogTimer !== null) {
      clearTimeout(this.sendWatchdogTimer);
      this.sendWatchdogTimer = null;
    }
  }

  /** Handle live thinking / todo / tool_start / tool_end frames: accumulate and
   *  upsert onto the streaming assistant message so the trace shows live. */
  private handleSseTrace(event: MessageEvent, kind: 'thinking' | 'todo' | 'tool_start' | 'tool_end'): void {
    const payload = this.parseSsePayload(event.data);
    if (!payload || !this.isMatchingActiveRequest(payload)) {
      this.sseDebug(`${kind} dropped:`, !payload ? 'invalid JSON' : 'message_id mismatch',
        'frame:', payload?.message_id, 'active:', this.activeRequestMessageId);
      return;
    }

    // An agent lane's frame (node tag other than the supervisor's) goes to
    // that lane; the supervisor's and untagged frames stay on the main trace.
    if (laneNodeOf(payload)) {
      this.streamingLanes = applyLaneFrame(
        this.streamingLanes, kind, payload, () => `tool-${this.toolIdCounter++}`,
      );
      this.upsertStreamingTraceFields();
      return;
    }

    if (kind === 'thinking' && typeof payload.text === 'string') {
      this.streamingThinking += payload.text;
    } else if (kind === 'todo' && Array.isArray(payload.todos)) {
      this.streamingTodos = payload.todos;
    } else if (kind === 'tool_start' && typeof payload.tool === 'string') {
      this.streamingToolCalls = [
        ...this.streamingToolCalls,
        { id: `tool-${this.toolIdCounter++}`, tool: payload.tool, status: 'running' },
      ];
    } else if (kind === 'tool_end') {
      this.streamingToolCalls = this.settleToolCall(
        this.streamingToolCalls,
        typeof payload.tool === 'string' ? payload.tool : undefined,
      );
    } else {
      return;
    }

    this.upsertStreamingTraceFields();
  }

  private settleToolCall(calls: ToolCallEntry[], tool?: string): ToolCallEntry[] {
    return settleToolCall(calls, tool);
  }

  /** Force every still-running tool to `done` (finalize / error / stream close). */
  private settleAllToolCalls(): void {
    this.streamingToolCalls = settleAllToolCalls(this.streamingToolCalls);
    this.streamingLanes = settleAllLanes(this.streamingLanes);
  }

  /** Live cumulative usage frame: kept on the turn and shown once it settles. */
  private handleSseUsage(event: MessageEvent): void {
    const payload = this.parseSsePayload(event.data);
    if (!payload || !this.isMatchingActiveRequest(payload)) {
      return;
    }
    const usage = parseChatUsage(payload.usage);
    if (!usage) {
      return;
    }
    this.streamingUsage = usage;
    if (this.streamingAssistantMessageId != null) {
      this.messages = this.messages.map((message) => (
        message.id === this.streamingAssistantMessageId ? { ...message, usage } : message
      ));
    }
  }

  /** Live `token` frame: kept for `done`, never put in the bubble here. */
  private handleSseToken(event: MessageEvent): void {
    const payload = this.parseSsePayload(event.data);
    if (!payload || !this.isMatchingActiveRequest(payload)) {
      return;
    }
    if (typeof payload.token !== 'string') {
      return;
    }
    // An agent lane's text is its own work, shown in its lane; only the
    // supervisor's (or an untagged) stream is a candidate for the answer.
    if (laneNodeOf(payload)) {
      this.streamingLanes = applyLaneFrame(
        this.streamingLanes, 'token', payload, () => `tool-${this.toolIdCounter++}`,
      );
      this.upsertStreamingTraceFields();
      return;
    }
    this.streamedText += payload.token;
  }

  public usageText(message: WorkspaceMessage): string {
    return message.usage ? formatChatUsage(message.usage) : '';
  }

  private upsertStreamingTraceFields(): void {
    const traceFields = {
      thinkingText: this.streamingThinking || undefined,
      todos: this.streamingTodos,
      toolCalls: this.streamingToolCalls.length ? this.streamingToolCalls : undefined,
      lanes: this.streamingLanes.length ? this.streamingLanes : undefined,
    };

    if (this.streamingAssistantMessageId == null) {
      const messageId = this.nextMessageId();
      this.streamingAssistantMessageId = messageId;
      this.messages = [
        ...this.messages,
        { id: messageId, author: 'assistant', text: '', streaming: true, ...traceFields, timestamp: new Date() },
      ];
      return;
    }

    this.messages = this.messages.map((message) => (
      message.id === this.streamingAssistantMessageId
        ? { ...message, streaming: true, ...traceFields }
        : message
    ));
  }

  /**
   * A page this turn created or updated (`artifact` frame): a card on the
   * forming answer, and the page opens in the side panel.
   */
  private handleSseArtifact(event: MessageEvent): void {
    const payload = this.parseSsePayload(event.data);
    if (!payload || typeof payload.artifact_id !== 'string' || !this.isMatchingActiveRequest(payload)) {
      return;
    }
    const ref: ArtifactRef = {
      artifact_id: payload.artifact_id,
      version: Number(payload.version) || 0,
      title: typeof payload.title === 'string' ? payload.title : '',
      expires_at: payload.expires_at ?? null,
      op: payload.op,
    };
    if (this.streamingAssistantMessageId == null) {
      this.upsertStreamingAssistantMessage('');
    }
    const id = this.streamingAssistantMessageId;
    this.messages = this.messages.map((message) => {
      if (message.id !== id) {
        return message;
      }
      const others = (message.liveArtifacts ?? []).filter((a) => a.artifact_id !== ref.artifact_id);
      return { ...message, liveArtifacts: [...others, ref] };
    });
    this.openArtifactPanel(ref);
  }

  public openArtifactPanel(ref: { artifact_id: string; version?: number }): void {
    this.activeArtifact = { artifact_id: ref.artifact_id, version: ref.version || undefined };
  }

  public closeArtifactPanel(): void {
    this.activeArtifact = null;
  }

  /** `ui/message` from the page in the side panel: shown as a chip, sent only on Send. */
  public onArtifactMessage(message: ArtifactViewerMessage): void {
    const eventId = this.activeWorkspace?.event_id;
    if (message.conversation_key && eventId && message.conversation_key !== String(eventId)) {
      return;
    }
    this.pendingArtifactMessage = WorkspaceComponent.pendingFrom(message);
  }

  public sendPendingArtifactMessage(): void {
    const pending = this.pendingArtifactMessage;
    if (!pending || this.isSending || !this.activeWorkspace) {
      return;
    }
    this.sendMessage(pending);
  }

  public discardPendingArtifactMessage(): void {
    this.pendingArtifactMessage = null;
  }

  /** A page message relayed by a full-page viewer tab: taken (and acknowledged) only by the chat it belongs to. */
  private onRelayedArtifactMessage(data: unknown): void {
    if (!isArtifactRelayMessage(data)) {
      return;
    }
    const eventId = this.activeWorkspace?.event_id;
    if (!eventId || String(eventId) !== data.conversation_key) {
      return;
    }
    this.pendingArtifactMessage = WorkspaceComponent.pendingFrom(data);
    this.artifactChannel?.postMessage({ type: 'artifact-message-ack', artifact_id: data.artifact_id });
  }

  private static pendingFrom(message: ArtifactViewerMessage | ArtifactRelayMessage): PendingArtifactMessage {
    return {
      artifact_id: message.artifact_id,
      version: Number(message.version) || 0,
      title: message.title ?? '',
      text: message.text,
      data: message.data && typeof message.data === 'object' ? message.data : {},
    };
  }

  /** The supervisor asks the user a question; `done` follows with it as the text. */
  private handleSseAsk(event: MessageEvent): void {
    const payload = this.parseSsePayload(event.data);
    if (!payload || !this.isMatchingActiveRequest(payload)) {
      return;
    }
    this.streamingAsk = askOf(payload) ?? this.streamingAsk;
  }

  /** The question and notices of a settled reply, on that reply. */
  private applyTurnExtras(messageId: number, ask: ChatAsk | undefined, notices: ChatNotice[]): void {
    if (!ask && !notices.length) {
      return;
    }
    this.messages = this.messages.map((message) => {
      if (message.id !== messageId) {
        return message;
      }
      return {
        ...WorkspaceComponent.withAsk(message, ask),
        ...(notices.length ? { notices } : {}),
      };
    });
  }

  /** ``message`` carrying ``ask``; under options drawn as buttons, its text loses the options list. */
  private static withAsk(message: WorkspaceMessage, ask: ChatAsk | undefined): WorkspaceMessage {
    if (!ask) {
      return message;
    }
    const text = stripAskOptions(message.text, ask.options);
    const envelope = message.response;
    const part = envelope?.['text_response'] as Record<string, unknown> | undefined;
    const response = part && typeof part['data'] === 'string'
      ? { ...envelope, text_response: { ...part, data: stripAskOptions(part['data'], ask.options) } }
      : envelope;
    return { ...message, ask, text, response };
  }

  /** Only the last reply's question can still be answered, and not while a turn runs. */
  public canAnswerAsk(message: WorkspaceMessage): boolean {
    return !this.isSending && this.messages[this.messages.length - 1]?.id === message.id;
  }

  /** An option of the supervisor's question, sent as the user's answer. */
  public answerAsk(message: WorkspaceMessage, option: string): void {
    if (!this.canAnswerAsk(message)) {
      return;
    }
    this.messageInput = option;
    this.sendMessage();
  }

  private handleSseDone(event: MessageEvent): void {
    const payload = this.parseSsePayload(event.data);
    if (!payload) {
      this.sseDebug('done dropped: payload is not valid JSON', String(event.data).slice(0, 200));
      return;
    }
    if (!this.isMatchingActiveRequest(payload)) {
      this.sseDebug('done dropped: message_id mismatch',
        'frame:', payload?.message_id, 'active:', this.activeRequestMessageId, 'isSending:', this.isSending);
      return;
    }

    // A run can fail and still land on `done` rather than `error`, carrying
    // { error } or { status: 'failed' }. Without this it renders as a normal
    // reply — or as an empty bubble when there is no text alongside it.
    const errorText = this.doneErrorText(payload);
    if (errorText) {
      this.settleAllToolCalls();
      this.finalizeAgentMessage(`⚠ ${errorText}`, null, null);
      this.messages = this.messages.map((m) => (
        m.id === this.streamingAssistantMessageId ? { ...m, isError: true } : m
      ));
      this.resetStreamingState();
        return;
    }

    // The done frame carries the turn's final usage; it wins over the live frames.
    this.streamingUsage = parseChatUsage(payload?.usage) ?? this.streamingUsage;

    const envelope = this.extractResponseEnvelope(payload);
    const answerText = this.extractAssistantText(payload);
    const promptResults = this.extractPromptResults(payload);
    const hasVisual = !!envelope && WorkspaceComponent.hasVisualPart(envelope);
    // A reply whose answer is an object (no text of its own) shows what was
    // streamed, as the platform's workflow chat does, rather than nothing.
    const finalText = promptResults || hasVisual
      ? answerText
      : finalAnswerText(answerText, this.streamedText);
    this.sseDebug('done accepted',
      'textLen:', finalText.length, 'streamedFallback:', finalText !== answerText,
      'visual:', hasVisual, 'prompts:', !!promptResults,
      'bubbleId:', this.streamingAssistantMessageId);

    // Any tool left running is forced done as the turn settles.
    this.settleAllToolCalls();

    // Type the answer out for a prose-only reply. A chart, image or diagram is
    // revealed whole — typing the prose first would hold the visual back for the
    // whole reveal and make a live run look slower than a rebuilt one. The
    // streamed fallback is shown whole too: while it typed, the empty bubble
    // would show the envelope's JSON.
    const shouldTypeOut = !!answerText && !promptResults && !hasVisual;

    // A question from the supervisor (the `ask` frame, else the envelope's
    // `ask_user`) and the run's notices settle with the reply.
    const ask = this.streamingAsk ?? askOf(envelope?.['ask_user']);
    const notices = noticesOf(payload?.notices);

    if (finalText || envelope || promptResults || this.streamingAssistantMessageId != null) {
      const messageId = this.finalizeAgentMessage(shouldTypeOut ? '' : finalText, envelope, promptResults);
      this.applyTurnExtras(messageId, ask, notices);
      this.resetStreamingState();
      if (shouldTypeOut) {
        this.typeOutResponse(messageId, finalText);
      }
      return;
    }

    this.sseDebug('done had nothing to render — clearing state only');
    this.resetStreamingState();
  }

  private handleSseErrorEvent(event: MessageEvent): void {
    const payload = this.parseSsePayload(event.data);
    if (!payload || !this.isMatchingActiveRequest(payload)) {
      return;
    }

    const errText = typeof payload.error === 'string' ? payload.error : 'Failed to stream response.';
    this.settleAllToolCalls();
    // Settle the in-flight bubble (keep its streamed text) before the notice.
    if (this.streamingAssistantMessageId != null) {
      this.finalizeAgentMessage(null, null, null);
    }
    this.messages = [
      ...this.messages,
      {
        id: this.nextMessageId(),
        author: 'assistant',
        text: `⚠ ${errText}`,
        isError: true,
        streaming: false,
        // e.g. which tool servers were down when the agent's tools could not be bound.
        notices: noticesOf(payload.notices),
        timestamp: new Date(),
      },
    ];

    this.resetStreamingState();
  }

  /**
   * Settle the streaming assistant bubble: stop the caret (`streaming:false`),
   * apply the settled trace, and optionally set the final text (`null` keeps the
   * text already streamed). Creates the bubble if the turn produced none yet.
   */
  private finalizeAgentMessage(
    text: string | null,
    response: Record<string, unknown> | null,
    promptResults: PromptResult[] | null,
  ): number {
    if (this.streamingAssistantMessageId == null) {
      this.upsertStreamingAssistantMessage(text ?? '', response, promptResults);
    }
    const id = this.streamingAssistantMessageId!;
    const settledTools = this.streamingToolCalls.length ? this.streamingToolCalls : undefined;
    this.messages = this.messages.map((message) => (
      message.id === id
        ? {
            ...message,
            streaming: false,
            ...(text == null ? {} : { text }),
            ...(this.streamingThinking ? { thinkingText: this.streamingThinking } : {}),
            ...(this.streamingTodos ? { todos: this.streamingTodos } : {}),
            ...(settledTools ? { toolCalls: settledTools } : {}),
            ...(this.streamingLanes.length ? { lanes: this.streamingLanes } : {}),
            ...(this.streamingUsage ? { usage: this.streamingUsage } : {}),
            ...(response == null ? {} : { response }),
            ...(promptResults == null ? {} : { promptResults }),
          }
        : message
    ));
    return id;
  }

  /** Reveal `fullText` into the message progressively for a typed-out effect. */
  private typeOutResponse(messageId: number, fullText: string): void {
    this.stopTypewriter();
    let shown = 0;
    this.typeTimer = setInterval(() => {
      const remaining = fullText.length - shown;
      if (remaining <= 0) {
        this.stopTypewriter();
        return;
      }
      shown = Math.min(fullText.length, shown + Math.max(2, Math.ceil(remaining / 60)));
      const slice = fullText.slice(0, shown);
      this.messages = this.messages.map((message) => (
        message.id === messageId ? { ...message, text: slice } : message
      ));
        if (shown >= fullText.length) {
        this.stopTypewriter();
      }
    }, 16);
  }

  private stopTypewriter(): void {
    if (this.typeTimer !== null) {
      clearInterval(this.typeTimer);
      this.typeTimer = null;
    }
  }

  /** Interrupt an in-flight run: swap the streaming bubble for a stopped notice
   *  and ignore the cancelled turn's trailing SSE events (no backend cancel). */
  public stopRun(): void {
    if (!this.isSending) {
      return;
    }
    this.stopTypewriter();
    this.settleAllToolCalls();

    const stoppedText = '⏹ Stopped by user';
    if (this.streamingAssistantMessageId != null) {
      const id = this.streamingAssistantMessageId;
      const settledTools = this.streamingToolCalls.length ? this.streamingToolCalls : undefined;
      this.messages = this.messages.map((message) => (
        message.id === id
          ? {
              ...message,
              text: stoppedText,
              streaming: false,
              ...(settledTools ? { toolCalls: settledTools } : {}),
              ...(this.streamingLanes.length ? { lanes: this.streamingLanes } : {}),
            }
          : message
      ));
    } else {
      this.messages = [
        ...this.messages,
        { id: this.nextMessageId(), author: 'assistant', text: stoppedText, streaming: false, timestamp: new Date() },
      ];
    }

    this.runStopped = true;
    this.resetStreamingState();
  }

  /** Copy a message's content to the clipboard, flagging it briefly as copied. */
  public copyMessage(message: WorkspaceMessage): void {
    const text = this.messageToPlainText(message);
    if (!text) {
      return;
    }
    // Not navigator.clipboard directly: it is undefined in any non-secure
    // context, where the copy would fail silently and still flash "Copied".
    void copyTextToClipboard(text);
    this.copiedMessageId = message.id;
    if (this.copiedResetTimer !== null) {
      clearTimeout(this.copiedResetTimer);
    }
    this.copiedResetTimer = setTimeout(() => {
      this.copiedMessageId = null;
      this.copiedResetTimer = null;
    }, 1500);
  }

  private messageToPlainText(message: WorkspaceMessage): string {
    const parts: string[] = [];
    if (message.text) {
      parts.push(message.text);
    }
    const envelope = message.response;
    if (envelope) {
      // A diagram copies as its mermaid source; a chart as its ECharts option —
      // the only textual forms they have, and the ones worth pasting back into
      // an issue or a test.
      const diagram = WorkspaceComponent.nestedString(envelope, 'diagram_response', 'data');
      if (diagram) {
        parts.push('```mermaid\n' + diagram + '\n```');
      }
      const chart = envelope['chart_response'] ?? envelope['graph_response'];
      if (chart && !(Array.isArray(chart) && !chart.length)) {
        parts.push('```json\n' + JSON.stringify(chart, null, 2) + '\n```');
      }
    }
    if (message.promptResults?.length) {
      for (const prompt of message.promptResults) {
        parts.push(`- ${prompt.title}: ${prompt.prompt}`);
      }
    }
    return parts.join('\n\n');
  }

  private static nestedString(obj: Record<string, unknown>, firstKey: string, secondKey: string): string {
    const first = obj[firstKey];
    if (!first || typeof first !== 'object') {
      return '';
    }
    const second = (first as Record<string, unknown>)[secondKey];
    return typeof second === 'string' ? second.trim() : '';
  }

  private isMatchingActiveRequest(payload: any): boolean {
    if (!this.activeRequestMessageId) {
      return true;
    }

    const payloadMessageId = payload?.message_id;
    if (payloadMessageId == null) {
      return true;
    }

    if (String(payloadMessageId) === this.activeRequestMessageId) {
      return true;
    }

    // Some backends stamp SSE frames with a session/chat id rather than the
    // message_id the POST returned. The stream is already scoped to this
    // workspace's event, so while our turn is in flight accept its frames —
    // dropping them would strand the UI on the skeleton forever.
    return this.isSending;
  }

  private parseSsePayload(raw: string): any {
    try {
      return JSON.parse(raw);
    } catch {
      return null;
    }
  }

  private upsertStreamingAssistantMessage(
    text: string,
    response: Record<string, unknown> | null = null,
    promptResults: PromptResult[] | null = null,
  ): void {
    if (this.streamingAssistantMessageId == null) {
      const messageId = this.nextMessageId();
      this.streamingAssistantMessageId = messageId;
      this.messages = [
        ...this.messages,
        {
          id: messageId,
          author: 'assistant',
          text,
          streaming: true,
          response: response ?? undefined,
          promptResults: promptResults ?? undefined,
          timestamp: new Date(),
        },
      ];
      return;
    }

    this.messages = this.messages.map((message) => (
      message.id === this.streamingAssistantMessageId
        ? { ...message, text, ...(response == null ? {} : { response }), ...(promptResults == null ? {} : { promptResults }) }
        : message
    ));
  }

  /** An error carried by a `done` payload, as `{ error }` or `{ status: failed }`. */
  private doneErrorText(payload: any): string {
    const source = (payload?.response ?? payload) as Record<string, unknown> | null;
    if (!source || typeof source !== 'object') {
      return '';
    }
    const error = source['error'];
    if (typeof error === 'string' && error) {
      return error;
    }
    const status = source['status'];
    if (status === 'error' || status === 'failed') {
      const message = source['message'];
      return typeof message === 'string' && message ? message : 'The agent run failed.';
    }
    return '';
  }

  /**
   * The response envelope carried by a payload, in either shape:
   * `{ response: {...} }` or the response object on its own. Returns null
   * unless it actually carries a renderable part, so a bare `{ chat_id }`
   * never reaches the renderer as an envelope to dump.
   */
  private extractResponseEnvelope(payload: any): Record<string, unknown> | null {
    const source = (payload?.response ?? payload) as Record<string, unknown> | null;
    if (!source || typeof source !== 'object' || Array.isArray(source)) {
      return null;
    }
    const hasPart = WorkspaceComponent.RESPONSE_PART_KEYS.some(
      (key) => Object.prototype.hasOwnProperty.call(source, key),
    );
    return hasPart ? source : null;
  }

  /**
   * Whether an envelope carries something the renderer will draw rather than
   * write. The keys are always present — a text-only reply still ships
   * `graph_response: []` and `image_response: {}` — so the value has to be
   * inspected, not just the key.
   */
  private static hasVisualPart(envelope: Record<string, unknown>): boolean {
    return WorkspaceComponent.VISUAL_PART_KEYS.some((key) => {
      const part = envelope[key];
      if (!part || typeof part !== 'object') {
        return false;
      }
      return Array.isArray(part) ? part.length > 0 : Object.keys(part).length > 0;
    });
  }

  private extractAssistantText(payload: any): string {
    const response = payload?.response ?? payload;
    if (typeof response === 'string') {
      return response;
    }

    if (response?.text_response?.data) {
      const resolved = this.extractTextFromData(response.text_response.data);
      if (resolved !== null) return resolved;
    }

    if (typeof response?.message === 'string') {
      return response.message;
    }

    if (typeof payload?.message === 'string') {
      return payload.message;
    }

    return '';
  }

  private mapWorkspace(source: WorkspaceChatItem): WorkspaceItem {
    return {
      id: source.id,
      name: source.name,
      description: source.description,
      event_id: source.event_id,
      template_id: source.template_id,
      project_id: source.project_id,
      is_active: source.is_active,
      unreadCount: 0,
    };
  }

  private mapEventChat(entry: EventChatEntry): WorkspaceMessage {
    const message = typeof entry.message === 'string'
      ? (() => { try { return JSON.parse(entry.message); } catch { return entry.message; } })()
      : entry.message;
    const traceFields = entry.is_system ? parseTraceFrames(entry.trace) : null;
    // The API emits the user question and the agent response with the SAME `id`
    // (both are chat.id). Duplicate trackBy keys break *ngFor diffing, so derive
    // a unique id per role: even for the user turn, odd for the agent turn.
    const uniqueId = entry.is_system ? entry.id * 2 + 1 : entry.id * 2;
    const stored: WorkspaceMessage = {
      id: uniqueId,
      author: entry.is_system ? 'assistant' : 'user',
      text: this.extractText(entry.message),
      // Only an assistant turn carries a response envelope; a user turn is text.
      response: (entry.is_system ? this.extractResponseEnvelope(message) : null) ?? undefined,
      promptResults: this.extractPromptResults({ response: message }) ?? undefined,
      ...(traceFields ?? {}),
      timestamp: WorkspaceComponent.parseServerDate(entry.timestamp),
    };
    // A reloaded question from the supervisor: the stored reply's `ask_user`.
    const ask = entry.is_system && message && typeof message === 'object'
      ? askOf((message as Record<string, unknown>)['ask_user'])
      : undefined;
    return WorkspaceComponent.withAsk(stored, ask);
  }

  /**
   * Parses a server timestamp into a Date rendered in the browser's local zone.
   *
   * The API returns naive ISO strings ("2026-08-13T05:14:54.895284", no zone
   * suffix) which are UTC. `new Date()` reads a naive string as LOCAL time, so
   * every stored message rendered offset by the viewer's UTC offset — 5.5h in
   * IST. Stamping the Z makes it explicit; the DatePipe then converts back to
   * local correctly.
   */
  private static parseServerDate(value?: string | null): Date {
    if (!value) {
      return new Date();
    }
    const hasTimezone = /(?:z|[+-]\d{2}:?\d{2})$/i.test(value);
    const parsed = new Date(hasTimezone ? value : `${value}Z`);
    return isNaN(parsed.getTime()) ? new Date() : parsed;
  }

  private extractPromptResults(payload: any): PromptResult[] | null {
    const response = payload?.response ?? payload;
    const textData = response?.text_response?.data;
    if (!textData) return null;

    let parsed: any;
    if (typeof textData === 'string') {
      try {
        parsed = JSON.parse(textData);
      } catch {
        return null;
      }
    } else if (typeof textData === 'object') {
      parsed = textData;
    } else {
      return null;
    }

    const results = parsed?.results ?? parsed?.prompts;
    return Array.isArray(results) ? (results as PromptResult[]) : null;
  }

  private extractText(message: any): string {
    if (typeof message === 'string') {
      try {
        const parsed = JSON.parse(message);
        return this.extractTextFromData(parsed?.text_response?.data)
          ?? parsed?.text
          ?? message;
      } catch {
        return message;
      }
    }

    if (typeof message === 'object' && message) {
      return this.extractTextFromData(message?.text_response?.data)
        ?? message?.text
        ?? '';
    }

    return '';
  }

  /** Returns a human-readable summary from a text_response.data value.
   *  Returns null when the caller should fall through to the next candidate. */
  private extractTextFromData(data: any): string | null {
    if (!data) return null;
    if (typeof data !== 'string') return null;

    try {
      const parsed = JSON.parse(data);
      const results = parsed?.results ?? parsed?.prompts;
      if (Array.isArray(results)) {
        const count = results.length;
        return parsed.message ?? `Found ${count} prompt${count === 1 ? '' : 's'} matching your search.`;
      }
      // Valid JSON but not a prompt-results payload — return as plain string
      if (typeof parsed === 'object' && parsed !== null) return null;
    } catch {
      // Not JSON — treat as plain text
    }
    return data;
  }

  private nextMessageId(): number {
    // Live/optimistic messages get NEGATIVE ids so they can never collide with
    // persisted messages from mapEventChat (which derive positive ids from the
    // backend chat id). Colliding trackBy keys corrupt *ngFor diffing mid-stream.
    this.messageIdCounter += 1;
    return -this.messageIdCounter;
  }
}
