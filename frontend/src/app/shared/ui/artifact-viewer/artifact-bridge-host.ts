/* eslint-disable no-null/no-null -- the bridge protocol (JSON-RPC, the page's saved state) uses null for "none" */

/**
 * The host side of the artifact bridge: JSON-RPC 2.0 over `postMessage`
 * between a sandboxed artifact page and the app that frames it (artifacts
 * contract §5). The page side is `aos-bridge.js`, which the backend injects
 * as the first script of every rendered page.
 *
 * Deliberately framework-free — no Angular, no RxJS — so the same file can be
 * copied into the standalone app's frontend unchanged. Everything it needs
 * from its host (the frame, storage calls, what to do with a message) comes in
 * through the options.
 *
 * The frame is sandboxed without `allow-same-origin`, so its origin is the
 * opaque "null": the only trustworthy test of where a message came from is
 * `event.source === frame.contentWindow`, and replies go to `'*'`. Nothing
 * secret is ever posted into the frame — the reply carries the theme, the
 * locale, the page's own saved state and the artifact's id, version and title.
 */

export type ArtifactBridgeTheme = 'light' | 'dark';

/** The artifact a frame is showing, as `ui/initialize` reports it to the page. */
export interface IArtifactBridgeArtifact {
  id:string;
  version:number;
  title:string;
}

/** One action the page reported (`aos/action`), as the interactions route takes it. */
export interface IArtifactBridgeAction {
  kind:'action';
  name:string;
  data:Record<string, unknown>;
}

/** What a page asked to send as the user (`ui/message`). */
export interface IArtifactBridgeMessage {
  text:string;
  data:Record<string, unknown>;
}

export interface IArtifactBridgeHostOptions {
  /** The framed page's window, read at the moment a message arrives (an iframe keeps one across loads). */
  frameWindow:() => Window | null | undefined;
  artifact:IArtifactBridgeArtifact;
  theme:ArtifactBridgeTheme;
  locale:string;
  /** The page's saved state, for `ui/initialize`; null when it has none or it cannot be read. */
  loadState:() => Promise<Record<string, unknown> | null>;
  /** Persists `ui/update-model-context`, at most once per debounce window. */
  saveState:(data:Record<string, unknown>) => void;
  /** Persists a batch of `aos/action` events (at most `MAX_ACTIONS_PER_POST` per call). */
  sendActions:(version:number, events:IArtifactBridgeAction[]) => void;
  /** `ui/message`: the host shows it for the user to send or discard; it is never sent unasked. */
  onMessage?:(message:IArtifactBridgeMessage) => void;
  /** `ui/open-link`, already limited to http(s); the host confirms before opening. */
  onOpenLink?:(url:string) => void;
  /** `ui/notifications/size-changed`: the page's content height in CSS pixels. */
  onSizeChanged?:(height:number) => void;
  /** Where `message` events are listened for; the global window by default. */
  listenOn?:Pick<Window, 'addEventListener' | 'removeEventListener'>;
  /** The clock the rate limit reads; `Date.now` by default. */
  now?:() => number;
  stateDebounceMs?:number;
  actionBatchMs?:number;
}

/** The methods a page may call; anything else is dropped. */
export const BRIDGE_METHODS:ReadonlySet<string> = new Set([
  'ui/initialize',
  'ui/update-model-context',
  'aos/action',
  'ui/message',
  'ui/open-link',
  'ui/notifications/size-changed'
]);

/** A message longer than this, serialised, is dropped unread. */
export const MAX_MESSAGE_CHARS = 16_384;
/** At most this many messages a second per frame; the rest are dropped. */
export const MAX_MESSAGES_PER_SECOND = 10;
/** The interactions route takes at most this many events per request. */
export const MAX_ACTIONS_PER_POST = 50;
export const STATE_DEBOUNCE_MS = 1000;
export const ACTION_BATCH_MS = 2000;

interface IRpcMessage {
  jsonrpc:'2.0';
  id?:number | string | null;
  method:string;
  params?:unknown;
}

function isRecord(value:unknown):value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

/** The serialised length, or Infinity for a value that cannot be serialised (a cycle, a bigint). */
function serialisedLength(value:unknown):number {
  try {
    return JSON.stringify(value)?.length ?? Infinity;
  }
  catch {
    return Infinity;
  }
}

/** An http(s) address as the browser would open it, or undefined for anything else (javascript:, data:, relative). */
export function safeExternalUrl(url:unknown):string | undefined {
  if (typeof url !== 'string' || !url.trim()) { return undefined; }
  try {
    const parsed = new URL(url.trim());
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.href : undefined;
  }
  catch {
    return undefined;
  }
}

export class ArtifactBridgeHost {
  private readonly options:IArtifactBridgeHostOptions;
  private readonly listenOn:Pick<Window, 'addEventListener' | 'removeEventListener'>;
  private readonly now:() => number;
  private readonly listener:(event:MessageEvent) => void;
  /** When each recent accepted message arrived, for the per-second limit. */
  private arrivals:number[] = [];
  private theme:ArtifactBridgeTheme;
  /** The state as the page last set it; undefined until it is known (read or set). */
  private knownState:Record<string, unknown> | null | undefined;
  private pendingState:Record<string, unknown> | undefined;
  private stateTimer:ReturnType<typeof setTimeout> | undefined;
  private pendingActions:IArtifactBridgeAction[] = [];
  private actionTimer:ReturnType<typeof setTimeout> | undefined;
  private started = false;

  constructor(options:IArtifactBridgeHostOptions) {
    this.options = options;
    this.theme = options.theme;
    this.listenOn = options.listenOn ?? globalThis;
    this.now = options.now ?? Date.now;
    this.listener = (event:MessageEvent):void => {this.receive(event);};
  }

  /** Starts listening. Call before the frame's page can run, i.e. before or as its src is set. */
  public start():void {
    if (this.started) { return; }
    this.started = true;
    this.listenOn.addEventListener('message', this.listener as EventListener);
  }

  /** Tells the page the theme changed (`ui/notifications/host-context-changed`). */
  public setTheme(theme:ArtifactBridgeTheme):void {
    if (theme === this.theme) { return; }
    this.theme = theme;
    this.post({ jsonrpc: '2.0', method: 'ui/notifications/host-context-changed', params: { theme } });
  }

  /** Sends whatever is waiting on a timer now: the debounced state and the batched actions. */
  public flush():void {
    this.flushState();
    this.flushActions();
  }

  /** Stops listening and sends what is still waiting, so closing the viewer loses nothing the page reported. */
  public dispose():void {
    if (this.started) {
      this.listenOn.removeEventListener('message', this.listener as EventListener);
      this.started = false;
    }
    this.flush();
  }

  /** One `message` event: checked in the contract's order, then handled. Exposed for tests. */
  public receive(event:MessageEvent):void {
    const frame = this.options.frameWindow();
    if (!frame || event.source !== frame) { return; }
    const data = event.data as unknown;
    if (!isRecord(data) || data.jsonrpc !== '2.0') { return; }
    const method = data.method;
    if (typeof method !== 'string' || !BRIDGE_METHODS.has(method)) { return; }
    if (serialisedLength(data) > MAX_MESSAGE_CHARS) { return; }
    if (!this.withinRate()) { return; }
    this.handle(data as unknown as IRpcMessage);
  }

  private handle(message:IRpcMessage):void {
    const params = isRecord(message.params) ? message.params : {};
    switch (message.method) {
      case 'ui/initialize':
        void this.initialize(message.id);
        break;
      case 'ui/update-model-context':
        this.queueState(params.structuredContent);
        break;
      case 'aos/action':
        this.queueAction(params.name, params.data);
        break;
      case 'ui/message':
        this.message(params);
        break;
      case 'ui/open-link': {
        const url = safeExternalUrl(params.url);
        if (url) { this.options.onOpenLink?.(url); }
        break;
      }
      case 'ui/notifications/size-changed': {
        const height = params.height;
        if (typeof height === 'number' && Number.isFinite(height) && height >= 0) {
          this.options.onSizeChanged?.(height);
        }
        break;
      }
      default:
        break;
    }
  }

  /** A sliding one-second window: the eleventh message inside it is dropped. */
  private withinRate():boolean {
    const now = this.now();
    this.arrivals = this.arrivals.filter((at) => {return now - at < 1000;});
    if (this.arrivals.length >= MAX_MESSAGES_PER_SECOND) { return false; }
    this.arrivals.push(now);
    return true;
  }

  /**
   * The reply to `ui/initialize`. The state is what the page last set in this
   * frame if it set any (a reload must not bring back an older saved copy),
   * else what the server holds.
   */
  private async initialize(id:IRpcMessage['id']):Promise<void> {
    if (id === undefined || id === null) { return; }
    if (this.knownState === undefined) {
      try {
        this.knownState = await this.options.loadState();
      }
      catch {
        this.knownState = null;
      }
    }
    const { artifact, locale } = this.options;
    this.post({
      jsonrpc: '2.0',
      id,
      result: {
        hostContext: { theme: this.theme, locale },
        state: this.knownState ?? null,
        artifact: { id: artifact.id, version: artifact.version, title: artifact.title }
      }
    });
  }

  private queueState(content:unknown):void {
    if (!isRecord(content)) { return; }
    this.knownState = content;
    this.pendingState = content;
    if (this.stateTimer !== undefined) { clearTimeout(this.stateTimer); }
    this.stateTimer = setTimeout(() => {this.flushState();}, this.options.stateDebounceMs ?? STATE_DEBOUNCE_MS);
  }

  private flushState():void {
    if (this.stateTimer !== undefined) {
      clearTimeout(this.stateTimer);
      this.stateTimer = undefined;
    }
    const data = this.pendingState;
    this.pendingState = undefined;
    if (data) { this.options.saveState(data); }
  }

  private queueAction(name:unknown, data:unknown):void {
    if (typeof name !== 'string' || !name.trim()) { return; }
    this.pendingActions.push({ kind: 'action', name, data: isRecord(data) ? data : {} });
    this.actionTimer ??= setTimeout(() => {this.flushActions();}, this.options.actionBatchMs ?? ACTION_BATCH_MS);
  }

  private flushActions():void {
    if (this.actionTimer !== undefined) {
      clearTimeout(this.actionTimer);
      this.actionTimer = undefined;
    }
    const events = this.pendingActions;
    this.pendingActions = [];
    for (let at = 0; at < events.length; at += MAX_ACTIONS_PER_POST) {
      this.options.sendActions(this.options.artifact.version, events.slice(at, at + MAX_ACTIONS_PER_POST));
    }
  }

  /** The text parts of `ui/message`, joined; a message with no text is not offered to the user. */
  private message(params:Record<string, unknown>):void {
    const content = Array.isArray(params.content) ? params.content : [];
    const text = content
      .filter((part):part is Record<string, unknown> => {return isRecord(part) && part.type === 'text' && typeof part.text === 'string';})
      .map((part) => {return part.text as string;})
      .join('\n')
      .trim();
    if (!text) { return; }
    const data = isRecord(params.structuredContent) ? params.structuredContent : {};
    this.options.onMessage?.({ text, data });
  }

  /** To the frame's page. Its origin is opaque, so `'*'` is the only target that reaches it. */
  private post(message:Record<string, unknown>):void {
    const frame = this.options.frameWindow();
    try {
      frame?.postMessage(message, '*');
    }
    catch {
      // The frame went away between the check and the post; nothing to tell.
    }
  }
}
