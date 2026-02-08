// ============================================================
// Reachy Orchestrator — Dashboard (vanilla JS)
// ============================================================

(function () {
  'use strict';

  // ---- helpers ----
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => root.querySelectorAll(sel);

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'className') node.className = v;
      else if (k === 'textContent') node.textContent = v;
      else if (k.startsWith('on')) node.addEventListener(k.slice(2).toLowerCase(), v);
      else node.setAttribute(k, v);
    }
    for (const c of children) {
      if (typeof c === 'string') node.appendChild(document.createTextNode(c));
      else if (c) node.appendChild(c);
    }
    return node;
  }

  function formatUptime(seconds) {
    if (seconds == null) return '--';
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    const s = Math.floor(seconds % 60);
    return h + 'h ' + m + 'm ' + s + 's';
  }

  function shortId(id) {
    if (!id) return '--';
    return id.length > 12 ? id.slice(0, 12) + '...' : id;
  }

  function wsUrl(path) {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    return proto + '://' + location.host + path;
  }

  // ============================================================
  // HealthPoller
  // ============================================================
  class HealthPoller {
    constructor(intervalMs) {
      this.intervalMs = intervalMs || 5000;
      this._timer = null;
    }

    start() {
      this.poll();
      this._timer = setInterval(() => this.poll(), this.intervalMs);
    }

    stop() {
      if (this._timer) clearInterval(this._timer);
    }

    async poll() {
      try {
        const resp = await fetch('/health');
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        const data = await resp.json();
        this.render(data);
      } catch (err) {
        this.renderError(err);
      }
    }

    render(d) {
      var allGood = d.status === 'ok' && d.agent_connected && d.ollama_connected;
      var partial = d.status === 'ok' && (!d.agent_connected || !d.ollama_connected);
      var dot = $('#header-status');
      var text = $('#header-status-text');
      dot.className = 'status-dot ' + (allGood ? 'status-ok' : partial ? 'status-partial' : 'status-error');
      text.textContent = allGood ? 'All systems go' : partial ? 'Partial' : 'Degraded';

      this._badge('st-agent', d.agent_connected);
      this._badge('st-ollama', d.ollama_connected);
      this._badge('st-stt', d.stt_available);
      this._badge('st-tts', d.tts_available);
      this._badge('st-vision', d.vision_available);

      var modelsEl = $('#st-models');
      if (d.models_available && d.models_available.length) {
        modelsEl.textContent = d.models_available.join(', ');
        modelsEl.title = d.models_available.join('\n');
      } else {
        modelsEl.textContent = 'none';
      }

      $('#st-uptime').textContent = formatUptime(d.uptime_seconds);
    }

    renderError() {
      var dot = $('#header-status');
      var text = $('#header-status-text');
      dot.className = 'status-dot status-error';
      text.textContent = 'Unreachable';
      var ids = ['st-agent', 'st-ollama', 'st-stt', 'st-tts', 'st-vision'];
      for (var i = 0; i < ids.length; i++) {
        var b = $('#' + ids[i]);
        b.textContent = '--';
        b.className = 'status-badge status-unknown';
      }
      $('#st-models').textContent = '--';
      $('#st-uptime').textContent = '--';
    }

    _badge(id, value) {
      var b = $('#' + id);
      if (value === true) {
        b.textContent = 'OK';
        b.className = 'status-badge status-ok';
      } else if (value === false) {
        b.textContent = 'OFF';
        b.className = 'status-badge status-error';
      } else {
        b.textContent = '--';
        b.className = 'status-badge status-unknown';
      }
    }
  }

  // ============================================================
  // ChatManager
  // ============================================================
  class ChatManager {
    constructor() {
      this.ws = null;
      this.conversationId = null;
      this.streaming = false;
      this._reconnectDelay = 1000;
      this._reconnectTimer = null;
      this._streamingEl = null;
      this._streamedText = '';
      this._currentMsgEl = null;
    }

    init() {
      this.messagesEl = $('#messages');
      this.inputEl = $('#chat-input');
      this.sendBtn = $('#chat-send');
      this.modeEl = $('#mode-select');
      this.visionCheck = $('#include-vision');
      this.convIdEl = $('#chat-conv-id');
      this.newBtn = $('#chat-new-btn');

      var self = this;
      this.sendBtn.addEventListener('click', function () { self.send(); });
      this.inputEl.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          self.send();
        }
      });
      this.newBtn.addEventListener('click', function () { self.newConversation(); });

      this.connect();
    }

    connect() {
      if (this.ws && (this.ws.readyState === WebSocket.CONNECTING || this.ws.readyState === WebSocket.OPEN)) {
        return;
      }

      this._setWsStatus('connecting');
      this.ws = new WebSocket(wsUrl('/ws/conversation'));

      var self = this;

      this.ws.onopen = function () {
        self._reconnectDelay = 1000;
        self._setWsStatus('connected');
      };

      this.ws.onmessage = function (evt) {
        try {
          var msg = JSON.parse(evt.data);
          self._handleWsMessage(msg);
        } catch (err) {
          console.error('WS parse error:', err);
        }
      };

      this.ws.onerror = function () {
        self._setWsStatus('error');
      };

      this.ws.onclose = function () {
        self._setWsStatus('disconnected');
        self._scheduleReconnect();
      };
    }

    _scheduleReconnect() {
      var self = this;
      if (this._reconnectTimer) clearTimeout(this._reconnectTimer);
      this._reconnectTimer = setTimeout(function () {
        self._reconnectDelay = Math.min(self._reconnectDelay * 1.5, 15000);
        self.connect();
      }, this._reconnectDelay);
    }

    _setWsStatus(state) {
      var dot = $('#ws-dot');
      var text = $('#ws-text');
      var map = {
        connecting:   ['status-unknown', 'WebSocket: connecting...'],
        connected:    ['status-ok',      'WebSocket: connected'],
        disconnected: ['status-error',   'WebSocket: disconnected (reconnecting...)'],
        error:        ['status-error',   'WebSocket: error'],
      };
      var entry = map[state] || map.error;
      dot.className = 'status-dot ' + entry[0];
      text.textContent = entry[1];
    }

    send() {
      var text = this.inputEl.value.trim();
      if (!text || this.streaming) return;

      var mode = this.modeEl.value;
      var includeVision = this.visionCheck.checked;

      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this._addMessage('user', text);
        this.inputEl.value = '';

        var payload = { text: text, mode: mode };
        if (this.conversationId) payload.conversation_id = this.conversationId;
        if (includeVision) payload.include_vision = true;

        this.ws.send(JSON.stringify(payload));
        this.streaming = true;
        this.sendBtn.disabled = true;
        this._beginStreaming();
      } else {
        this._sendRest(text, mode, includeVision);
      }
    }

    async _sendRest(text, mode, includeVision) {
      this._addMessage('user', text);
      this.inputEl.value = '';
      this.sendBtn.disabled = true;

      try {
        var body = { text: text, mode: mode, include_vision: includeVision };
        if (this.conversationId) body.conversation_id = this.conversationId;

        var resp = await fetch('/conversation/message', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });

        if (!resp.ok) {
          var errData = {};
          try { errData = await resp.json(); } catch (e) { /* ignore */ }
          throw new Error(errData.detail || 'HTTP ' + resp.status);
        }

        var data = await resp.json();
        this.conversationId = data.conversation_id || this.conversationId;
        this._updateConvId();
        this._addMessage('assistant', data.text, {
          model: data.model_used,
          latency: data.latency_ms,
          expression: data.expression,
        });
      } catch (err) {
        this._addMessage('system', 'Error: ' + err.message);
      } finally {
        this.sendBtn.disabled = false;
      }
    }

    _beginStreaming() {
      this._streamedText = '';
      var msgEl = this._createMessageEl('assistant', '');
      this._streamingEl = msgEl.querySelector('.msg-text');
      this._streamingEl.classList.add('streaming-cursor');
      this.messagesEl.appendChild(msgEl);
      this._scrollToBottom();
      this._currentMsgEl = msgEl;
    }

    _handleWsMessage(msg) {
      switch (msg.type) {
        case 'token':
          if (this._streamingEl) {
            this._streamedText += msg.text;
            this._streamingEl.textContent = this._streamedText;
            this._scrollToBottom();
          }
          break;

        case 'done':
          if (this._streamingEl) {
            this._streamingEl.classList.remove('streaming-cursor');
            if (this._currentMsgEl) {
              var meta = el('div', { className: 'msg-meta' });
              if (msg.model_used) meta.appendChild(el('span', { textContent: msg.model_used }));
              if (msg.expression) meta.appendChild(el('span', { textContent: 'expr: ' + msg.expression }));
              this._currentMsgEl.appendChild(meta);
            }
          }
          if (msg.conversation_id) {
            this.conversationId = msg.conversation_id;
            this._updateConvId();
          }
          this.streaming = false;
          this.sendBtn.disabled = false;
          this._streamingEl = null;
          this._currentMsgEl = null;
          break;

        case 'error':
          if (this._streamingEl) {
            this._streamingEl.classList.remove('streaming-cursor');
            this._streamingEl.textContent = this._streamedText || '';
          }
          this._addMessage('system', 'Error: ' + (msg.detail || msg.text || 'Unknown error'));
          this.streaming = false;
          this.sendBtn.disabled = false;
          this._streamingEl = null;
          this._currentMsgEl = null;
          break;

        default:
          break;
      }
    }

    _addMessage(role, text, meta) {
      meta = meta || {};
      var msgEl = this._createMessageEl(role, text, meta);
      this.messagesEl.appendChild(msgEl);
      this._scrollToBottom();
    }

    _createMessageEl(role, text, meta) {
      meta = meta || {};
      var children = [
        el('div', { className: 'msg-role', textContent: role }),
        el('div', { className: 'msg-text', textContent: text }),
      ];
      if (meta.model || meta.latency != null) {
        var metaChildren = [];
        if (meta.model) metaChildren.push(el('span', { textContent: meta.model }));
        if (meta.latency != null) metaChildren.push(el('span', { textContent: Math.round(meta.latency) + 'ms' }));
        if (meta.expression) metaChildren.push(el('span', { textContent: 'expr: ' + meta.expression }));
        children.push(el('div', { className: 'msg-meta' }, metaChildren));
      }
      return el('div', { className: 'message role-' + role }, children);
    }

    _scrollToBottom() {
      var el = this.messagesEl;
      requestAnimationFrame(function () {
        el.scrollTop = el.scrollHeight;
      });
    }

    _updateConvId() {
      this.convIdEl.textContent = this.conversationId
        ? 'conv: ' + shortId(this.conversationId)
        : 'No active conversation';
    }

    newConversation() {
      this.conversationId = null;
      this._updateConvId();
      this.messagesEl.textContent = '';
      this._addMessage('system', 'New conversation started');
    }

    async loadConversation(conversationId) {
      this.conversationId = conversationId;
      this._updateConvId();
      this.messagesEl.textContent = '';

      try {
        var resp = await fetch('/conversation/history/' + conversationId + '?limit=50');
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        var data = await resp.json();
        var messages = data.messages || data || [];
        for (var i = 0; i < messages.length; i++) {
          var m = messages[i];
          this._addMessage(m.role || 'system', m.text || m.content || '', {
            model: m.model_used,
            latency: m.latency_ms,
          });
        }
        if (messages.length === 0) {
          this._addMessage('system', 'No messages in this conversation');
        }
      } catch (err) {
        this._addMessage('system', 'Failed to load history: ' + err.message);
      }
    }
  }

  // ============================================================
  // VisionPanel
  // ============================================================
  class VisionPanel {
    constructor() {
      this.busy = false;
    }

    init() {
      this.btn = $('#vision-btn');
      this.promptEl = $('#vision-prompt');
      this.resultEl = $('#vision-result');
      this.descEl = $('#vision-description');
      this.modelEl = $('#vision-model');
      this.latencyEl = $('#vision-latency');
      this.errorEl = $('#vision-error');

      var self = this;
      this.btn.addEventListener('click', function () { self.capture(); });
    }

    async capture() {
      if (this.busy) return;
      this.busy = true;
      this.btn.disabled = true;
      this.btn.textContent = 'Capturing...';
      this.errorEl.classList.add('hidden');
      this.resultEl.classList.add('hidden');

      try {
        var body = {};
        var prompt = this.promptEl.value.trim();
        if (prompt) body.prompt = prompt;

        var resp = await fetch('/vision/describe', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });

        if (!resp.ok) {
          var errData = {};
          try { errData = await resp.json(); } catch (e) { /* ignore */ }
          throw new Error(errData.detail || 'HTTP ' + resp.status);
        }

        var data = await resp.json();
        this.descEl.textContent = data.description || '(no description)';
        this.modelEl.textContent = data.model_used || '';
        this.latencyEl.textContent = data.latency_ms != null ? Math.round(data.latency_ms) + 'ms' : '';
        this.resultEl.classList.remove('hidden');
      } catch (err) {
        this.errorEl.textContent = err.message;
        this.errorEl.classList.remove('hidden');
      } finally {
        this.busy = false;
        this.btn.disabled = false;
        this.btn.textContent = 'Capture & Describe';
      }
    }
  }

  // ============================================================
  // HistoryPanel
  // ============================================================
  class HistoryPanel {
    constructor(chatManager) {
      this.chat = chatManager;
      this.activeId = null;
    }

    init() {
      this.listEl = $('#history-list');
      this.refreshBtn = $('#history-refresh');

      var self = this;
      this.refreshBtn.addEventListener('click', function () { self.load(); });
      this.load();
    }

    async load() {
      try {
        var resp = await fetch('/conversation/list?limit=50');
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        var data = await resp.json();
        var conversations = data.conversations || data || [];
        this.render(conversations);
      } catch (err) {
        this.listEl.textContent = '';
        this.listEl.appendChild(
          el('li', { className: 'history-empty', textContent: 'Error: ' + err.message })
        );
      }
    }

    render(conversations) {
      this.listEl.textContent = '';

      if (!conversations.length) {
        this.listEl.appendChild(
          el('li', { className: 'history-empty', textContent: 'No conversations yet' })
        );
        return;
      }

      var self = this;
      for (var i = 0; i < conversations.length; i++) {
        var conv = conversations[i];
        var id = conv.conversation_id || conv.id || '';
        var preview = conv.last_message || conv.preview || '';
        var count = conv.message_count || conv.count || 0;
        var isActive = id === this.activeId;

        var item = el('li', {
          className: 'history-item' + (isActive ? ' active' : ''),
        }, [
          el('span', { className: 'history-id', textContent: shortId(id) }),
          el('span', { className: 'history-preview', textContent: preview }),
          el('div', { className: 'history-meta' }, [
            el('span', { textContent: count + ' msgs' }),
          ]),
        ]);

        // Closure for click handler
        (function (convId) {
          item.addEventListener('click', function () { self._select(convId); });
        })(id);

        this.listEl.appendChild(item);
      }
    }

    _select(id) {
      this.activeId = id;
      var items = $$('.history-item', this.listEl);
      for (var i = 0; i < items.length; i++) {
        var item = items[i];
        var itemId = item.querySelector('.history-id').textContent;
        item.classList.toggle('active', itemId === shortId(id));
      }
      this.chat.loadConversation(id);
    }
  }

  // ============================================================
  // Boot
  // ============================================================
  document.addEventListener('DOMContentLoaded', function () {
    var health = new HealthPoller(5000);
    health.start();

    var chat = new ChatManager();
    chat.init();

    var vision = new VisionPanel();
    vision.init();

    var history = new HistoryPanel(chat);
    history.init();
  });

})();
