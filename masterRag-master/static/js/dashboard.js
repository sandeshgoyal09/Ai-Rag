// ── Dashboard Logic ────────────────────────────────────────

const API_BASE = '';
const token = localStorage.getItem('token');
const username = localStorage.getItem('username') || 'User';
const email = localStorage.getItem('email') || '';

// Auth guard
if (!token) {
    window.location.href = '/';
}

// ── Init ───────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    // Set user info
    document.getElementById('userName').textContent = username;
    document.getElementById('userEmail').textContent = email;
    document.getElementById('userAvatar').textContent = username.charAt(0).toUpperCase();

    // Load data
    loadDocuments();
    loadHistory();

    // Setup upload
    setupUpload();
});

// ── Auth Headers ───────────────────────────────────────────

function authHeaders(extra = {}) {
    return {
        'Authorization': `Bearer ${token}`,
        ...extra
    };
}

function logout() {
    localStorage.removeItem('token');
    localStorage.removeItem('username');
    localStorage.removeItem('email');
    window.location.href = '/';
}

// ── Toast Notifications ────────────────────────────────────

function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    
    const icons = { success: '✓', error: '✕', info: 'ℹ' };
    toast.innerHTML = `<span>${icons[type] || 'ℹ'}</span> ${message}`;
    
    container.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(30px)';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// ── Document Upload ────────────────────────────────────────

function setupUpload() {
    const area = document.getElementById('uploadArea');
    const input = document.getElementById('fileInput');

    area.addEventListener('click', () => input.click());

    area.addEventListener('dragover', (e) => {
        e.preventDefault();
        area.classList.add('dragging');
    });

    area.addEventListener('dragleave', () => {
        area.classList.remove('dragging');
    });

    area.addEventListener('drop', (e) => {
        e.preventDefault();
        area.classList.remove('dragging');
        if (e.dataTransfer.files.length > 0) {
            uploadFile(e.dataTransfer.files[0]);
        }
    });

    input.addEventListener('change', () => {
        if (input.files.length > 0) {
            uploadFile(input.files[0]);
        }
    });
}

async function uploadFile(file) {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
        showToast('Only PDF files are supported', 'error');
        return;
    }

    const progress = document.getElementById('uploadProgress');
    const progressBar = document.getElementById('uploadProgressBar');
    progress.style.display = 'block';
    progressBar.style.width = '30%';

    showToast(`Uploading "${file.name}"...`, 'info');

    const formData = new FormData();
    formData.append('file', file);

    try {
        progressBar.style.width = '60%';

        const res = await fetch(`${API_BASE}/api/documents/upload`, {
            method: 'POST',
            headers: authHeaders(),
            body: formData
        });

        progressBar.style.width = '90%';
        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.detail || 'Upload failed');
        }

        progressBar.style.width = '100%';
        showToast(`"${file.name}" ingested successfully!`, 'success');
        loadDocuments();

    } catch (err) {
        showToast(err.message, 'error');
    } finally {
        setTimeout(() => {
            progress.style.display = 'none';
            progressBar.style.width = '0%';
        }, 1000);
    }
}

// ── Load Documents ─────────────────────────────────────────

async function loadDocuments() {
    try {
        const res = await fetch(`${API_BASE}/api/documents`, {
            headers: authHeaders()
        });

        if (!res.ok) return;
        const data = await res.json();
        const list = document.getElementById('docList');

        if (!data.documents || data.documents.length === 0) {
            list.innerHTML = `
                <div style="padding: 1rem; text-align: center; color: var(--text-muted); font-size: 0.8rem;">
                    No documents yet
                </div>`;
            return;
        }

        list.innerHTML = data.documents.map(doc => {
            const date = doc.uploaded_at ? new Date(doc.uploaded_at).toLocaleDateString() : '';
            return `
                <div class="doc-item">
                    <span class="doc-item-icon">📄</span>
                    <span class="doc-item-name" title="${escapeHtml(doc.file_name)}">${escapeHtml(doc.file_name)}</span>
                    <span class="doc-item-date">${date}</span>
                </div>`;
        }).join('');

    } catch (err) {
        console.error('Failed to load documents:', err);
    }
}

// ── Load History ───────────────────────────────────────────

async function loadHistory() {
    try {
        const res = await fetch(`${API_BASE}/api/history`, {
            headers: authHeaders()
        });

        if (!res.ok) return;
        const data = await res.json();
        const list = document.getElementById('historyList');

        if (!data.history || data.history.length === 0) {
            list.innerHTML = `
                <div style="padding: 1rem; text-align: center; color: var(--text-muted); font-size: 0.8rem;">
                    No queries yet
                </div>`;
            return;
        }

        list.innerHTML = data.history.map(h => {
            const time = h.timestamp ? new Date(h.timestamp).toLocaleString() : '';
            return `
                <div class="history-item" onclick="loadHistoryItem(this)" 
                     data-query="${escapeAttr(h.query)}" 
                     data-answer="${escapeAttr(h.answer)}"
                     data-factchecked="${h.fact_checked || false}">
                    <div class="history-item-query">${escapeHtml(h.query)}</div>
                    <div class="history-item-time">${time}</div>
                </div>`;
        }).join('');

    } catch (err) {
        console.error('Failed to load history:', err);
    }
}

function loadHistoryItem(el) {
    const query = el.dataset.query;
    const answer = el.dataset.answer;
    const factChecked = el.dataset.factchecked === 'true';

    // Add to chat
    addMessage('user', query);
    addMessage('assistant', answer, factChecked);
}

// ── Query ──────────────────────────────────────────────────

function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendQuery();
    }
}

function autoResize(el) {
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 150) + 'px';
}

async function sendQuery() {
    const input = document.getElementById('chatInput');
    const sendBtn = document.getElementById('sendBtn');
    const query = input.value.trim();

    if (!query) return;

    const factCheck = document.getElementById('factCheckToggle').checked;

    // Clear input
    input.value = '';
    input.style.height = 'auto';

    // Hide empty state
    const empty = document.getElementById('chatEmpty');
    if (empty) empty.style.display = 'none';

    // Add user message
    addMessage('user', query);

    // Show thinking indicator
    const thinkingId = showThinking();

    // Disable input
    sendBtn.disabled = true;
    input.disabled = true;

    try {
        const res = await fetch(`${API_BASE}/api/query`, {
            method: 'POST',
            headers: authHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({
                query: query,
                apply_fact_check: factCheck
            })
        });

        removeThinking(thinkingId);

        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.detail || 'Query failed');
        }

        addMessage('assistant', data.answer, data.fact_checked);

        // Refresh history
        loadHistory();

    } catch (err) {
        removeThinking(thinkingId);
        addMessage('assistant', `❌ Error: ${err.message}`, false);
    } finally {
        sendBtn.disabled = false;
        input.disabled = false;
        input.focus();
    }
}

// ── Chat Rendering ─────────────────────────────────────────

function addMessage(role, content, factChecked = false) {
    const chatArea = document.getElementById('chatArea');
    const div = document.createElement('div');
    div.className = `chat-message ${role}`;

    const avatar = role === 'user' 
        ? username.charAt(0).toUpperCase() 
        : '🤖';

    const renderedContent = role === 'assistant' 
        ? renderAnswer(content) 
        : escapeHtml(content);

    const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    
    const factBadge = (role === 'assistant' && factChecked) 
        ? `<span class="fact-badge">✓ Fact Checked</span>` 
        : '';

    div.innerHTML = `
        <div class="msg-avatar">${avatar}</div>
        <div>
            <div class="msg-content">${renderedContent}</div>
            <div class="msg-meta">
                <span class="msg-time">${now}</span>
                ${factBadge}
            </div>
        </div>
    `;

    chatArea.appendChild(div);
    chatArea.scrollTop = chatArea.scrollHeight;
}

function renderAnswer(text) {
    if (!text) return '';

    // 1. Replace <base_64>...</base_64> with actual images
    text = text.replace(/<base_64>([\s\S]*?)<\/base_64>/g, (match, b64) => {
        b64 = b64.trim();
        // Detect if it's already a data URL or raw base64
        const src = b64.startsWith('data:') ? b64 : `data:image/png;base64,${b64}`;
        return `<img class="rendered-image" src="${src}" alt="Document visual" loading="lazy">`;
    });

    // 2. Replace <image_id>...</image_id> tags (should already be resolved by backend)
    text = text.replace(/<image_id>([\s\S]*?)<\/image_id>/g, (match, id) => {
        return `<span class="source-tag">📎 Image: ${escapeHtml(id.trim())}</span>`;
    });

    // 3. Convert markdown-style formatting
    // Bold
    text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    // Italic
    text = text.replace(/\*(.*?)\*/g, '<em>$1</em>');
    // Inline code
    text = text.replace(/`([^`]+)`/g, '<code>$1</code>');

    // 4. Convert code blocks
    text = text.replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');

    // 5. Convert markdown tables
    text = convertMarkdownTables(text);

    // 6. Convert headers
    text = text.replace(/^#### (.*$)/gm, '<h4>$1</h4>');
    text = text.replace(/^### (.*$)/gm, '<h3>$1</h3>');
    text = text.replace(/^## (.*$)/gm, '<h2>$1</h2>');
    text = text.replace(/^# (.*$)/gm, '<h1>$1</h1>');

    // 7. Convert lists
    text = text.replace(/^\s*[-*] (.*$)/gm, '<li>$1</li>');
    text = text.replace(/(<li>.*<\/li>\n?)+/gs, '<ul>$&</ul>');

    // 8. Convert numbered lists
    text = text.replace(/^\s*\d+\.\s+(.*$)/gm, '<li>$1</li>');

    // 9. Source tags
    text = text.replace(/\[source:(.*?)\]/g, '<span class="source-tag">📎 $1</span>');

    // 10. Convert newlines to paragraphs (but not inside pre/table)
    text = text.replace(/\n\n/g, '</p><p>');

    // 11. Line breaks
    text = text.replace(/\n/g, '<br>');

    return text;
}

function convertMarkdownTables(text) {
    // This regex looks for a standard Markdown table:
    // 1. A header row (containing at least one |)
    // 2. A separator row (containing pipes, dashes, and colons)
    // 3. Optional further data rows
    const tableRegex = /((?:^|\n)\|?.*\|.*\|?(?:\r?\n)\|?\s*[:\- ]+\|[\- :|]*\s*\|?(?:\r?\n(?:\|?.*\|.*\|?(?:\r?\n?))*))/g;

    return text.replace(tableRegex, (match) => {
        // Handle leading newline if present
        const hasLeadingNewline = match.startsWith('\n') || match.startsWith('\r\n');
        const lines = match.trim().split(/\r?\n/);
        if (lines.length < 2) return match;

        const parseRow = (line) => {
            let cells = line.split('|');
            // If the line starts and ends with a pipe, splitting gives empty first and last elements
            if (line.trim().startsWith('|')) cells.shift();
            if (line.trim().endsWith('|')) cells.pop();
            return cells.map(c => c.trim());
        };

        const headerCells = parseRow(lines[0]);
        const separatorRow = lines[1];
        const dataRows = lines.slice(2);

        // Parse alignment from separator row
        const separatorCells = parseRow(separatorRow);
        const alignments = separatorCells.map(cell => {
            if (cell.startsWith(':') && cell.endsWith(':')) return 'center';
            if (cell.endsWith(':')) return 'right';
            if (cell.startsWith(':')) return 'left';
            return '';
        });

        let html = (hasLeadingNewline ? '\n' : '') + '<div class="table-wrapper"><table><thead><tr>';
        headerCells.forEach((h, i) => {
            const align = alignments[i] ? ` style="text-align: ${alignments[i]}"` : '';
            html += `<th${align}>${h}</th>`;
        });
        html += '</tr></thead><tbody>';

        dataRows.forEach(rowLine => {
            if (!rowLine.trim()) return;
            const cells = parseRow(rowLine);
            html += '<tr>';
            for (let i = 0; i < headerCells.length; i++) {
                const align = alignments[i] ? ` style="text-align: ${alignments[i]}"` : '';
                html += `<td${align}>${cells[i] || ''}</td>`;
            }
            html += '</tr>';
        });

        html += '</tbody></table></div>';
        return html;
    });
}

// ── Thinking Indicator ─────────────────────────────────────

let thinkingCounter = 0;

function showThinking() {
    const chatArea = document.getElementById('chatArea');
    const id = `thinking-${++thinkingCounter}`;
    const div = document.createElement('div');
    div.id = id;
    div.className = 'chat-message assistant';
    div.innerHTML = `
        <div class="msg-avatar">🤖</div>
        <div class="thinking">
            <div class="thinking-dots">
                <span></span><span></span><span></span>
            </div>
            Analyzing your query...
        </div>
    `;
    chatArea.appendChild(div);
    chatArea.scrollTop = chatArea.scrollHeight;
    return id;
}

function removeThinking(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

// ── Sidebar Toggle (mobile) ───────────────────────────────

function toggleSidebar() {
    document.getElementById('sidebar').classList.toggle('open');
}

// ── Helpers ────────────────────────────────────────────────

function escapeHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

function escapeAttr(str) {
    if (!str) return '';
    return str
        .replace(/&/g, '&amp;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
}
