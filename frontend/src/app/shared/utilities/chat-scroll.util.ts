/**
 * Scroll behaviour for a chat message list — auto-scroll to the newest message,
 * "scrolled up" detection, a scroll-to-bottom button, and a new-messages
 * indicator. Framework-agnostic: a component attaches its scroll container and
 * reads the public flags in its template.
 *
 * Typical wiring:
 *   private readonly scroll = new ChatScrollController();
 *   ngAfterViewInit()  { this.scroll.attach(this.scrollEl.nativeElement); }
 *   onScroll()         { this.scroll.handleScroll(); this.cdr.markForCheck(); }
 *   // after messages change (streaming, history, send):
 *   this.scroll.onContentChanged(true);
 */
export class ChatScrollController {
  /** Distance (px) from the bottom still treated as "at the bottom". */
  public nearBottomThreshold = 80;

  /** True when the user has scrolled up far enough to warrant a jump button. */
  public showScrollToBottom = false;

  /** True when new content arrived while the user was scrolled up. */
  public hasNewMessages = false;

  private el:HTMLElement | undefined;
  /**
   * Whether the viewport should follow new content. Maintained from scroll
   * events (i.e. the position *before* content grows) so `onContentChanged`
   * doesn't misread "at bottom" after the list gets taller.
   */
  private stickToBottom = true;
  /** Where the viewport was at the last scroll event, to tell scrolling up from following down. */
  private lastScrollTop = 0;
  /** Re-pins after content that grows late — see `attach`. */
  private growthObserver?:MutationObserver;
  private settleTimer?:ReturnType<typeof globalThis.setTimeout>;
  private renderFrame?:number;

  /** Binds the scrollable container element (or null to detach). */
  public attach(el:HTMLElement | null):void {
    this.growthObserver?.disconnect();
    this.growthObserver = undefined;
    this.el = el ?? undefined;
    this.lastScrollTop = el?.scrollTop ?? 0;
    if (!el || typeof MutationObserver === 'undefined') { return; }

    // A message's height is not settled when it is scrolled into view: charts,
    // diagrams and images mount into the bubble a beat later and grow it by
    // hundreds of pixels, leaving the viewport resting mid-answer with no
    // scroll event to correct it. So while the reader is pinned, any growth
    // re-pins; a reader who scrolled up is left where they are, as always.
    this.growthObserver = new MutationObserver(() => {
      if (!this.stickToBottom) { return; }
      this.scrollToBottom();
      // Once more after the burst settles — a chart's own canvas arrives a
      // frame or two after the node the mutation reported.
      globalThis.clearTimeout(this.settleTimer);
      this.settleTimer = globalThis.setTimeout(() => {
        if (this.stickToBottom) { this.scrollToBottom(); }
      }, 250);
    });
    this.growthObserver.observe(el, { childList: true, subtree: true });
  }

  /** Whether the viewport is currently pinned near the bottom. */
  public isNearBottom():boolean {
    const el = this.el;
    if (!el) { return true; }
    return el.scrollHeight - el.scrollTop - el.clientHeight <= this.nearBottomThreshold;
  }

  /**
   * Call on the container's `scroll` event; refreshes stick/button/indicator
   * state. Only scrolling *up* lets go of the bottom: a smooth scroll on its
   * way down, or content growing under a pinned viewport, passes through
   * positions that are not near the bottom without the reader having left it.
   */
  public handleScroll():void {
    const el = this.el;
    const near = this.isNearBottom();
    const movedUp = !!el && el.scrollTop < this.lastScrollTop;
    this.lastScrollTop = el?.scrollTop ?? 0;
    if (near) {
      this.stickToBottom = true;
      this.hasNewMessages = false;
    }
    else if (movedUp) {
      this.stickToBottom = false;
    }
    this.showScrollToBottom = !near;
  }

  /**
   * Call after the message list changes. Auto-scrolls when the user was pinned
   * to the bottom; otherwise flags that new messages are waiting so callers can
   * show a "new messages" pill instead of yanking the viewport down.
   */
  public onContentChanged(smooth = false):void {
    if (this.stickToBottom) {
      this.scrollToBottom(smooth);
    }
 else {
      this.hasNewMessages = true;
    }
  }

  /**
   * Re-pins to the bottom WITHOUT scrolling now — for use right before content
   * is appended (e.g. on send), so the imminent `onContentChanged` scrolls the
   * new content into view. Avoids the smooth-scroll race where mid-animation
   * scroll events would flip the stick flag back off.
   */
  public pinToBottom():void {
    this.stickToBottom = true;
    this.showScrollToBottom = false;
    this.hasNewMessages = false;
  }

  /**
   * Jumps to the newest message and re-pins to the bottom. Callers usually
   * ask before the line they added is in the DOM — an OnPush component
   * appends it and marks for check, and the render comes at the end of the
   * task — so the jump is made now and again just before the next paint,
   * when the bottom is where the render put it.
   */
  public scrollToBottom(smooth = false):void {
    const el = this.el;
    if (!el) { return; }
    this.stickToBottom = true;
    this.showScrollToBottom = false;
    this.hasNewMessages = false;
    const jump = ():void => {el.scrollTo({ top: el.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });};
    jump();
    if (typeof requestAnimationFrame === 'undefined') { return; }
    cancelAnimationFrame(this.renderFrame ?? 0);
    this.renderFrame = requestAnimationFrame(() => {
      if (this.stickToBottom && this.el === el) { jump(); }
    });
  }
}
