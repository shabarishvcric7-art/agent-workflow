(function () {
  "use strict";
  if (window.aos) return;
  var seq = 0, pending = {}, themeCbs = [];
  function post(msg) { try { window.parent.postMessage(msg, "*"); } catch (e) {} }
  function notify(method, params) { post({ jsonrpc: "2.0", method: method, params: params || {} }); }
  function request(method, params) {
    var id = ++seq;
    return new Promise(function (resolve) {
      pending[id] = resolve;
      post({ jsonrpc: "2.0", id: id, method: method, params: params || {} });
      setTimeout(function () { if (pending[id]) { delete pending[id]; resolve(null); } }, 5000);
    });
  }
  window.addEventListener("message", function (e) {
    if (e.source !== window.parent) return;
    var m = e.data;
    if (!m || m.jsonrpc !== "2.0") return;
    if (m.id != null && pending[m.id]) { var r = pending[m.id]; delete pending[m.id]; r(m.result || null); return; }
    if (m.method === "ui/notifications/host-context-changed" && m.params) {
      aos.theme = m.params.theme || aos.theme;
      document.documentElement.setAttribute("data-theme", aos.theme);
      themeCbs.forEach(function (cb) { try { cb(aos.theme); } catch (err) {} });
    }
  });
  var aos = window.aos = {
    state: null, theme: "light", artifact: null,
    setContext: function (data) { notify("ui/update-model-context", { structuredContent: data == null ? {} : data }); },
    action: function (name, data) { notify("aos/action", { name: String(name), data: data == null ? {} : data }); },
    sendMessage: function (text, data) {
      notify("ui/message", { role: "user", content: [{ type: "text", text: String(text) }], structuredContent: data == null ? {} : data });
    },
    openLink: function (url) { notify("ui/open-link", { url: String(url) }); },
    onThemeChange: function (cb) { if (typeof cb === "function") themeCbs.push(cb); }
  };
  aos.ready = request("ui/initialize", { protocolVersion: "aos-1" }).then(function (res) {
    if (res) {
      aos.state = res.state == null ? null : res.state;
      aos.artifact = res.artifact || null;
      if (res.hostContext && res.hostContext.theme) aos.theme = res.hostContext.theme;
    }
    document.documentElement.setAttribute("data-theme", aos.theme);
    return aos;
  });
  document.addEventListener("click", function (e) {
    var el = e.target && e.target.closest ? e.target.closest("[data-aos-action]") : null;
    if (!el) return;
    var data = {};
    try { data = JSON.parse(el.getAttribute("data-aos-data") || "{}"); } catch (err) { data = {}; }
    aos.action(el.getAttribute("data-aos-action"), data);
  }, true);
  var lastH = 0;
  function size() {
    var h = Math.ceil(document.documentElement.scrollHeight);
    if (h !== lastH) { lastH = h; notify("ui/notifications/size-changed", { height: h }); }
  }
  if (typeof ResizeObserver === "function") {
    document.addEventListener("DOMContentLoaded", function () { new ResizeObserver(size).observe(document.documentElement); size(); });
  }
})();
