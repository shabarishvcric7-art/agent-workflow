/* AgentOS page format v1 (aos1): behaviour for the aos-* components.
   Runs after aos-bridge.js when the page is shown in AgentOS, and on its own in a
   downloaded file, so every use of window.aos is optional. */
(function () {
  "use strict";
  var root = document.documentElement;
  var aos = window.aos = window.aos || { theme: "light", onThemeChange: function () {} };

  function token(name) {
    return getComputedStyle(root).getPropertyValue(name).trim();
  }
  /** The i-th colour of the AgentOS chart palette (wraps after 8). */
  aos.color = function (i) {
    var n = ((Number(i) || 0) % 8 + 8) % 8 + 1;
    return token("--aos-chart-" + n);
  };
  /** A step of the sequential scale, 1 (light) to 9 (strong), for heatmaps. */
  aos.scale = function (step) {
    var n = Math.max(1, Math.min(9, Math.round(Number(step) || 1)));
    return token("--aos-scale-" + n);
  };
  aos.token = token;

  // ------------------------------------------------------------ tables
  function wrapTables(scope) {
    var tables = scope.querySelectorAll("table");
    for (var i = 0; i < tables.length; i++) {
      var t = tables[i];
      if (t.parentElement && t.parentElement.classList.contains("aos-table-wrap")) continue;
      var wrap = document.createElement("div");
      wrap.className = "aos-table-wrap";
      t.parentNode.insertBefore(wrap, t);
      wrap.appendChild(t);
    }
  }

  function cellValue(row, index) {
    var cell = row.cells[index];
    if (!cell) return "";
    var raw = cell.getAttribute("data-sort-value");
    return raw != null ? raw : cell.textContent.trim();
  }
  function asNumber(text) {
    var cleaned = String(text).replace(/[,\s$€£%]/g, "");
    if (cleaned === "" || isNaN(cleaned)) return null;
    return parseFloat(cleaned);
  }
  function sortBy(table, th) {
    var headRow = th.parentElement;
    var index = Array.prototype.indexOf.call(headRow.children, th);
    var body = table.tBodies[0];
    if (!body) return;
    var dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
    var ths = headRow.children;
    for (var i = 0; i < ths.length; i++) ths[i].removeAttribute("aria-sort");
    th.setAttribute("aria-sort", dir);
    var rows = Array.prototype.slice.call(body.rows);
    rows.sort(function (a, b) {
      var x = cellValue(a, index), y = cellValue(b, index);
      var nx = asNumber(x), ny = asNumber(y);
      var cmp = nx != null && ny != null ? nx - ny : String(x).localeCompare(String(y), undefined, { numeric: true, sensitivity: "base" });
      return dir === "ascending" ? cmp : -cmp;
    });
    rows.forEach(function (r) { body.appendChild(r); });
  }
  function initSortable(scope) {
    var tables = scope.querySelectorAll("table[data-aos-sortable]");
    for (var i = 0; i < tables.length; i++) {
      (function (table) {
        var head = table.tHead && table.tHead.rows[0];
        if (!head) return;
        Array.prototype.forEach.call(head.cells, function (th) {
          th.tabIndex = 0;
          th.addEventListener("click", function () { sortBy(table, th); });
          th.addEventListener("keydown", function (e) {
            if (e.key === "Enter" || e.key === " ") { e.preventDefault(); sortBy(table, th); }
          });
        });
      })(tables[i]);
    }
  }

  // ------------------------------------------------------------ tabs
  function initTabs(scope) {
    var groups = scope.querySelectorAll(".aos-tabs");
    for (var g = 0; g < groups.length; g++) {
      (function (group) {
        var tabs = group.querySelectorAll("[data-aos-tab]");
        var panels = group.querySelectorAll("[data-aos-panel]");
        if (!tabs.length) return;
        function show(name) {
          for (var i = 0; i < tabs.length; i++) {
            var on = tabs[i].getAttribute("data-aos-tab") === name;
            tabs[i].setAttribute("aria-selected", on ? "true" : "false");
            tabs[i].setAttribute("role", "tab");
          }
          for (var j = 0; j < panels.length; j++) {
            panels[j].hidden = panels[j].getAttribute("data-aos-panel") !== name;
          }
          resizeCharts();
        }
        var first = tabs[0].getAttribute("data-aos-tab");
        for (var i = 0; i < tabs.length; i++) {
          if (tabs[i].getAttribute("aria-selected") === "true") first = tabs[i].getAttribute("data-aos-tab");
          tabs[i].addEventListener("click", function (e) { show(e.currentTarget.getAttribute("data-aos-tab")); });
        }
        show(first);
      })(groups[g]);
    }
  }

  // ------------------------------------------------------------ charts
  var charts = [];
  function themeObject() {
    var fg = token("--aos-fg"), muted = token("--aos-muted"), border = token("--aos-border");
    var palette = [];
    for (var i = 0; i < 8; i++) palette.push(aos.color(i));
    return {
      color: palette,
      backgroundColor: "transparent",
      textStyle: { color: fg, fontFamily: token("--aos-font") },
      title: { textStyle: { color: fg, fontWeight: 600, fontSize: 14 } },
      legend: { textStyle: { color: muted } },
      tooltip: { backgroundColor: token("--aos-surface"), borderColor: border, textStyle: { color: fg } },
      categoryAxis: { axisLine: { lineStyle: { color: border } }, axisTick: { lineStyle: { color: border } }, axisLabel: { color: muted }, splitLine: { lineStyle: { color: border } } },
      valueAxis: { axisLine: { lineStyle: { color: border } }, axisLabel: { color: muted }, splitLine: { lineStyle: { color: border } } }
    };
  }
  /** Theme for pages that call echarts.init(el, aos.echartsTheme()) themselves. */
  aos.echartsTheme = themeObject;

  function optionFor(spec) {
    var type = String(spec.type || "bar").toLowerCase();
    var series = Array.isArray(spec.series) ? spec.series : [];
    var x = Array.isArray(spec.x) ? spec.x : [];
    var unit = spec.unit ? String(spec.unit) : "";
    var fmt = function (v) { return unit ? v + " " + unit : v; };
    var option = {
      animation: false,
      grid: { left: 8, right: 16, top: series.length > 1 ? 36 : 16, bottom: 8, containLabel: true },
      tooltip: { trigger: type === "pie" || type === "donut" || type === "scatter" ? "item" : "axis", valueFormatter: unit ? fmt : undefined },
      legend: series.length > 1 || type === "pie" || type === "donut" ? { top: 0, type: "scroll" } : undefined
    };
    // "colors": ["ok","warn","risk"] picks token colours by meaning, in series
    // (or slice) order: ok|warn|risk|info|accent|muted|chart-1..8.
    if (Array.isArray(spec.colors) && spec.colors.length) {
      option.color = spec.colors.map(function (name, i) {
        var v = /^[a-z0-9-]+$/.test(String(name)) ? token("--aos-" + name) : "";
        return v || aos.color(i);
      });
    }
    if (spec.title) { option.title = { text: String(spec.title), left: 0, top: 0 }; option.grid.top += 28; if (option.legend) option.legend.top = 28; }
    if (type === "pie" || type === "donut") {
      var s = series[0] || {};
      var data = (s.data || []).map(function (v, i) {
        return v && typeof v === "object" ? v : { name: x[i] != null ? String(x[i]) : String(i + 1), value: v };
      });
      option.series = [{ type: "pie", name: s.name || "", radius: type === "donut" ? ["45%", "70%"] : "70%", center: ["50%", "56%"], data: data, label: { color: token("--aos-muted") } }];
      return option;
    }
    var horizontal = !!spec.horizontal;
    var cat = { type: "category", data: x };
    var val = { type: "value", axisLabel: unit ? { formatter: function (v) { return fmt(v); } } : undefined };
    if (type === "scatter") { cat = { type: "value", scale: true }; val.scale = true; }
    option.xAxis = horizontal ? val : cat;
    option.yAxis = horizontal ? cat : val;
    option.series = series.map(function (s) {
      var t = type === "area" ? "line" : type;
      var out = { type: t, name: s.name || "", data: s.data || [] };
      if (type === "area") out.areaStyle = { opacity: 0.18 };
      if (t === "line") { out.smooth = !!spec.smooth; out.symbolSize = 6; }
      if (spec.stacked && (t === "bar" || type === "area")) out.stack = "total";
      if (t === "bar") out.barMaxWidth = 40;
      return out;
    });
    return option;
  }

  function renderCharts() {
    charts.forEach(function (c) { try { c.chart.dispose(); } catch (e) {} });
    charts = [];
    var els = document.querySelectorAll(".aos-chart[data-aos-chart]");
    if (!els.length) return;
    if (!window.echarts) {
      for (var k = 0; k < els.length; k++) els[k].innerHTML = '<div class="aos-chart__error">Chart library unavailable</div>';
      return;
    }
    var theme = themeObject();
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      var spec;
      try { spec = JSON.parse(el.getAttribute("data-aos-chart") || "{}"); }
      catch (e) { el.innerHTML = '<div class="aos-chart__error">Chart data is not valid JSON</div>'; continue; }
      if (spec.height) el.style.height = Math.max(160, Math.min(640, Number(spec.height) || 280)) + "px";
      try {
        var chart = window.echarts.init(el, theme, { renderer: "canvas" });
        chart.setOption(optionFor(spec));
        charts.push({ el: el, chart: chart });
      } catch (e) {
        el.innerHTML = '<div class="aos-chart__error">Chart could not be drawn</div>';
      }
    }
  }
  function resizeCharts() {
    charts.forEach(function (c) { try { c.chart.resize(); } catch (e) {} });
  }
  aos.renderCharts = renderCharts;

  // ------------------------------------------------------------ start
  function start() {
    var main = document.querySelector(".aos-main") || document.body;
    wrapTables(main);
    initSortable(main);
    initTabs(main);
    renderCharts();
    if (typeof ResizeObserver === "function") {
      var pending = false;
      new ResizeObserver(function () {
        if (pending) return;
        pending = true;
        requestAnimationFrame(function () { pending = false; resizeCharts(); });
      }).observe(main);
    }
    if (typeof aos.onThemeChange === "function") aos.onThemeChange(function () { renderCharts(); });
    if (aos.ready && typeof aos.ready.then === "function") {
      aos.ready.then(function () { renderCharts(); });
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
