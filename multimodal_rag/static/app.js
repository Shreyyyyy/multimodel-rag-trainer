// ── State ───────────────────────────────────────────────────────────────
const state = {
    documents: [],
    loading: false,
    currentQuery: '',
    results: null
};

// ── DOM Elements ────────────────────────────────────────────────────────
const elements = {
    dropZone: document.getElementById('drop-zone'),
    fileInput: document.getElementById('file-input'),
    queryInput: document.getElementById('query-input'),
    sendBtn: document.getElementById('send-btn'),
    chatMessages: document.getElementById('chat-messages'),
    chunksContainer: document.getElementById('chunks-container'),
    historyContainer: document.getElementById('ingestion-history'),
    docCount: document.getElementById('doc-count'),
    activeFilter: document.getElementById('active-filter'),
    contextModal: document.getElementById('context-modal'),
    modalText: document.getElementById('modal-text'),
    closeModal: document.querySelector('.close-modal'),
    pipelineDashboard: document.getElementById('pipeline-dashboard'),
    pipelineInfo: document.getElementById('pipeline-info'),

    docDetail: document.getElementById('doc-detail'),
    docDetailBody: document.getElementById('doc-detail-body'),
    docChunks: document.getElementById('doc-chunks'),
    closeDetail: document.getElementById('close-detail'),

    steps: {
        ingest: document.getElementById('step-ingest'),
        chunk: document.getElementById('step-chunk'),
        embed: document.getElementById('step-embed'),
        index: document.getElementById('step-index')
    }
};

// ── Initialization ───────────────────────────────────────────────────────
async function init() {
    await refreshDocList();
    setupEventListeners();
    autoResizeTextarea();
}

// ── API Calls ────────────────────────────────────────────────────────────
async function apiCall(endpoint, options = {}) {
    try {
        const response = await fetch(endpoint, options);

        // Try to extract useful error details even when backend returns non-JSON
        if (!response.ok) {
            let detail = '';
            const ct = response.headers.get('content-type') || '';
            try {
                if (ct.includes('application/json')) {
                    const error = await response.json();
                    detail = error.detail || JSON.stringify(error);
                } else {
                    detail = await response.text();
                }
            } catch (_) {
                detail = '';
            }
            throw new Error(detail || `API request failed (${response.status})`);
        }

        // Some responses might not be JSON (defensive)
        const ct = response.headers.get('content-type') || '';
        if (ct.includes('application/json')) return await response.json();
        return await response.text();
    } catch (err) {
        console.error(err);
        showToast(err.message || 'Request failed', 'error');
        return null;
    }
}

async function ingestFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    
    // UI: Show Flowchart
    elements.pipelineDashboard.style.display = 'block';
    resetFlowchart();
    updateFlowStep('ingest', 'active', `Extracting ${file.name}...`);

    // Add temporary loading indicator to history
    const tempId = 'ingest-' + Date.now();
    addIngestItem({ source: file.name, loading: true }, tempId);

    // Phase 1: Ingest (Simulated visualization of the atomic backend call)
    setTimeout(() => updateFlowStep('chunk', 'active', 'Analyzing document structure...'), 800);
    setTimeout(() => updateFlowStep('embed', 'active', 'Generating vector embeddings...'), 1600);
    setTimeout(() => updateFlowStep('index', 'active', 'Updating FAISS index...'), 2400);

    const data = await apiCall('/ingest', {
        method: 'POST',
        body: formData
    });

    if (data) {
        completeFlowchart(`Success: ${file.name} indexed.`);
        replaceIngestItem(tempId, data);
        await refreshDocList();
    } else {
        errorFlowchart(`Failed to process ${file.name}`);
        removeIngestItem(tempId);
    }
}

// ── Flowchart Helpers ──────────────────────────────────────────────────
function resetFlowchart() {
    Object.values(elements.steps).forEach(el => {
        el.classList.remove('active', 'complete', 'error');
    });
}

function updateFlowStep(stepId, state, message) {
    const el = elements.steps[stepId];
    if (!el) return;
    
    // Set previous steps to complete
    const stepOrder = ['ingest', 'chunk', 'embed', 'index'];
    const idx = stepOrder.indexOf(stepId);
    for(let i=0; i < idx; i++) {
        elements.steps[stepOrder[i]].classList.add('complete');
        elements.steps[stepOrder[i]].classList.remove('active');
    }

    el.classList.add(state);
    elements.pipelineInfo.innerText = message;
}

function completeFlowchart(msg) {
    Object.values(elements.steps).forEach(el => {
        el.classList.add('complete');
        el.classList.remove('active');
    });
    elements.pipelineInfo.innerText = msg;
    setTimeout(() => {
        elements.pipelineDashboard.style.opacity = '0';
        setTimeout(() => {
            elements.pipelineDashboard.style.display = 'none';
            elements.pipelineDashboard.style.opacity = '1';
        }, 500);
    }, 4000);
}

function errorFlowchart(msg) {
    elements.pipelineInfo.innerText = msg;
    elements.pipelineInfo.style.color = '#ef4444';
    setTimeout(() => {
        elements.pipelineInfo.style.color = '';
        elements.pipelineDashboard.style.display = 'none';
    }, 5000);
}

async function runQuery(query) {
    if (!query.trim()) return;

    // Add User Message
    addMessage(query, 'user');
    elements.queryInput.value = '';
    elements.queryInput.style.height = 'auto';

    // Set Loading state
    const botMsgId = addMessage('Thinking...', 'bot', true);

    // Make sure the request doesn't hang forever in the UI
    const controller = new AbortController();
    const timeoutMs = 45000;
    const t = setTimeout(() => controller.abort(), timeoutMs);

    const data = await apiCall('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, k: 5 }),
        signal: controller.signal
    });
    clearTimeout(t);

    if (data && typeof data === 'object') {
        const snippet = (data.llm_context || '').slice(0, 400);
        updateBotMessage(
            botMsgId,
            snippet ? snippet + ((data.llm_context || '').length > 400 ? '…' : '') :
            'Retrieved results. Open context to view.'
        );
        renderChunks(data.chunks || []);
        updateActiveFilter(data.metadata_filter);
        state.lastContext = data.llm_context;

        const msgEl = document.getElementById(botMsgId);
        if (msgEl) {
            const actionBtn = document.createElement('button');
            actionBtn.className = 'view-context-btn';
            actionBtn.innerText = 'View assembled context';
            actionBtn.onclick = () => showModal(state.lastContext || '');
            msgEl.appendChild(actionBtn);
        }
    } else if (data === null) {
        updateBotMessage(botMsgId, 'No response from API (or request failed). Check server logs.');
    } else {
        updateBotMessage(botMsgId, 'Unexpected response format from API.');
    }
}

async function refreshDocList() {
    const data = await apiCall('/documents');
    if (data) {
        state.documents = data.documents;
        elements.docCount.innerText = `${data.documents.length} Docs Indexed`;
    }
}

// ── UI Helpers ───────────────────────────────────────────────────────────
function addMessage(text, role, isBot = false) {
    const id = 'msg-' + Date.now();
    const div = document.createElement('div');
    div.className = `message ${role}`;
    div.id = id;
    div.innerText = text;
    
    // Remove empty state if present
    const empty = elements.chatMessages.querySelector('.empty-state');
    if (empty) empty.style.display = 'none';

    elements.chatMessages.appendChild(div);
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
    return id;
}

function updateBotMessage(id, text) {
    const el = document.getElementById(id);
    if (el) el.innerText = text;
}

function addIngestItem(doc, id) {
    const div = document.createElement('div');
    div.className = 'ingest-item';
    div.id = id;

    const tooltip = doc.chunking_strategy
        ? `Chunking: ${doc.chunking_strategy}\nWhy: ${doc.chunking_reason || ''}`
        : '';

    div.title = tooltip;
    div.innerHTML = `
        <span class="name">${doc.source}</span>
        <div class="meta">
            ${doc.loading ? '<span class="loading-spin">⏳</span> Processing...' :
            `<span class="badge">${doc.classified_type}</span> ${doc.num_chunks} chunks`}
        </div>
    `;
    elements.historyContainer.prepend(div);
}

function replaceIngestItem(id, data) {
    const el = document.getElementById(id);
    if (el) {
        const tooltip = data.chunking_strategy
            ? `Chunking: ${data.chunking_strategy}\nWhy: ${data.chunking_reason || ''}`
            : '';
        el.title = tooltip;

        const params = (data.chunking_parameters && Object.keys(data.chunking_parameters).length)
            ? ` • ${Object.entries(data.chunking_parameters).map(([k,v]) => `${k}=${v}`).join(', ')}`
            : '';

        const when = data.uploaded_at ? new Date(data.uploaded_at * 1000).toLocaleString() : '';
        const ver = data.version ? `v${data.version}` : '';

        el.innerHTML = `
            <span class="name">${data.source} <span style="color:#94a3b8; font-size:0.75rem;">${ver}${when ? ` • ${when}` : ''}</span></span>
            <div class="meta">
                <span class="badge">${data.classified_type}</span>
                <span>${data.num_chunks} chunks</span>
                <span>${data.processing_time_s}s</span>
            </div>
            <div class="row-info" style="font-size: 0.65rem; color: #94a3b8; margin-top: 4px;">
                ${data.chunk_summary.map(s => `${s.count} ${s.chunk_type}`).join(' • ')}${params}
            </div>
            <div class="row-info" style="font-size: 0.65rem; color: #cbd5e1; margin-top: 4px;">
                ${data.chunking_strategy ? `Chunking: ${data.chunking_strategy}` : ''}
            </div>
        `;

        el.onclick = () => showDocumentDetail(data);
        el.style.cursor = 'pointer';
    }
}

async function showDocumentDetail(doc) {
    if (!doc || !doc.doc_id) return;

    const detail = await apiCall(`/documents/${doc.doc_id}`);
    if (!detail || typeof detail !== 'object') return;

    elements.docDetail.style.display = 'block';

    const params = (doc.chunking_parameters && Object.keys(doc.chunking_parameters).length)
        ? Object.entries(doc.chunking_parameters).map(([k, v]) => `${k}: ${v}`).join('<br>')
        : '—';

    const summary = doc.document_summary ? `<div style="margin-top:8px;"><b>Summary</b><br><div style="white-space:pre-wrap;">${escapeHtml(doc.document_summary)}</div></div>` : '';

    elements.docDetailBody.innerHTML = `
        <div><b>Doc ID:</b> ${doc.doc_id}</div>
        <div style="margin-top:6px;"><b>Type:</b> ${doc.classified_type} (${doc.classified_size})</div>
        <div style="margin-top:6px;"><b>Token count:</b> ${doc.token_count}</div>
        <div style="margin-top:6px;"><b>Chunking strategy:</b> ${escapeHtml(doc.chunking_strategy || '—')}</div>
        <div style="margin-top:6px;"><b>Why:</b> ${escapeHtml(doc.chunking_reason || '—')}</div>
        <div style="margin-top:6px;"><b>Parameters:</b><br>${params}</div>
        ${summary}
    `;

    const chunks = detail.chunks || [];

    // Group chunks by chunk_type for easy understanding
    const groups = {};
    chunks.forEach((c, idx) => {
        const key = c.chunk_type || 'content';
        if (!groups[key]) groups[key] = [];
        groups[key].push({ ...c, __idx: idx });
    });

    const groupOrder = ['summary', 'section_summary', 'content', 'structured', 'caption'];
    const groupKeys = [...new Set([...groupOrder, ...Object.keys(groups)])].filter(k => groups[k] && groups[k].length);

    elements.docChunks.innerHTML = `
        <div style="margin-top:10px;"><b>Chunks</b> <span style="color:#94a3b8;">(${chunks.length} total)</span></div>
        ${groupKeys.map(g => {
            const items = groups[g];
            return `
                <div style="margin-top:12px; padding:10px; border:1px solid var(--border); border-radius:12px; background:#0b12201a;">
                    <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
                        <div>
                            <b>${escapeHtml(g)}</b>
                            <span style="color:#94a3b8;">(${items.length})</span>
                        </div>
                    </div>
                    <div style="margin-top:10px; display:flex; flex-direction:column; gap:10px;">
                        ${items.map(c => `
                            <div class="chunk-card" onclick="window.__showChunkModal(${c.__idx})">
                                <div class="chunk-meta">
                                    <span class="chunk-tag">#${c.__idx + 1} <span>(${c.type}/${c.chunk_type}${c.section ? ` • ${c.section}` : ''})</span></span>
                                </div>
                                <p class="chunk-text">${escapeHtml((c.text || '').substring(0, 200))}${(c.text || '').length > 200 ? '...' : ''}</p>
                            </div>
                        `).join('')}
                    </div>
                </div>
            `;
        }).join('')}
    `;

    // Provide a safe way for inline onclick to open modal
    window.__docChunksCache = chunks;
    window.__showChunkModal = (idx) => {
        const t = (window.__docChunksCache && window.__docChunksCache[idx] && window.__docChunksCache[idx].text) || '';
        showModal(t);
    };
}

function escapeHtml(str) {
    return (str || '').replace(/[&<>'"]/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;','\'':'&#39;'}[c]));
}

function removeIngestItem(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

function renderChunks(chunks) {
    elements.chunksContainer.innerHTML = '';
    if (!chunks.length) {
        elements.chunksContainer.innerHTML = '<div class="no-results">No relevant chunks found.</div>';
        return;
    }

    chunks.forEach(c => {
        const div = document.createElement('div');
        div.className = 'chunk-card';
        div.innerHTML = `
            <div class="chunk-meta">
                <span class="chunk-tag">${c.source} <span>(${c.type}/${c.chunk_type})</span></span>
                <span class="score-badge">${(c.rerank_score || c.score).toFixed(3)}</span>
            </div>
            <p class="chunk-text">${c.text.substring(0, 180)}${c.text.length > 180 ? '...' : ''}</p>
        `;
        div.onclick = () => showModal(c.text);
        elements.chunksContainer.appendChild(div);
    });
}

function updateActiveFilter(filter) {
    if (filter) {
        const [key, val] = Object.entries(filter)[0];
        elements.activeFilter.innerText = `Intent: ${val}`;
        elements.activeFilter.style.display = 'block';
    } else {
        elements.activeFilter.style.display = 'none';
    }
}

function showModal(text) {
    elements.modalText.innerText = text;
    elements.contextModal.style.display = 'block';
}

function showToast(msg, type = 'info') {
    console.log(`[${type}] ${msg}`);
}

// ── Event Handlers ───────────────────────────────────────────────────────
function setupEventListeners() {
    if (elements.closeDetail) {
        elements.closeDetail.onclick = () => {
            elements.docDetail.style.display = 'none';
        };
    }
    elements.dropZone.onclick = () => elements.fileInput.click();
    elements.fileInput.onchange = (e) => {
        [...e.target.files].forEach(file => ingestFile(file));
    };

    elements.dropZone.ondragover = (e) => {
        e.preventDefault();
        elements.dropZone.style.borderColor = 'var(--primary)';
        elements.dropZone.style.background = '#6366f111';
    };

    elements.dropZone.ondragleave = () => {
        elements.dropZone.style.borderColor = 'var(--border)';
        elements.dropZone.style.background = 'transparent';
    };

    elements.dropZone.ondrop = (e) => {
        e.preventDefault();
        [...e.dataTransfer.files].forEach(file => ingestFile(file));
        elements.dropZone.style.borderColor = 'var(--border)';
    };

    elements.sendBtn.onclick = () => runQuery(elements.queryInput.value);
    elements.queryInput.onkeydown = (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            runQuery(elements.queryInput.value);
        }
    };

    elements.closeModal.onclick = () => elements.contextModal.style.display = 'none';
    window.onclick = (e) => {
        if (e.target === elements.contextModal) elements.contextModal.style.display = 'none';
    };
}

function autoResizeTextarea() {
    elements.queryInput.addEventListener('input', function() {
        this.style.height = 'auto';
        this.style.height = Math.min(this.scrollHeight, 200) + 'px';
    });
}

function setQuery(q) {
    elements.queryInput.value = q;
    elements.queryInput.dispatchEvent(new Event('input'));
    elements.queryInput.focus();
}

// Start
init();
