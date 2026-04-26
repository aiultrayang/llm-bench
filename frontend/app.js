let charts = {};

function showPage(page) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.getElementById(`page-${page}`).classList.add('active');
    document.querySelector(`[data-page="${page}"]`).classList.add('active');
    if (page === 'history') loadHistory();
    if (page === 'visualize') loadVizSessions();
    if (page === 'engines') {
        loadEngineStatus();
        loadAllEngineParams();
        loadEngineEnv(currentEngineTab);
    }
}

function generateTokenList(start, step, max) {
    const list = [];
    for (let v = start; v <= max; v += step) {
        list.push(v);
    }
    return list;
}

function updatePreview() {
    const start = parseInt(document.getElementById('input-start').value) || 1024;
    const step = parseInt(document.getElementById('input-step').value) || 1024;
    const max = parseInt(document.getElementById('input-max').value) || 65536;
    const list = generateTokenList(start, step, max);
    const estimate = document.getElementById('input-estimate');
    const preview = document.getElementById('token-preview');
    estimate.value = `${list.length} 个点`;
    if (list.length <= 8) {
        preview.textContent = list.join(', ');
    } else {
        preview.textContent = `${list.slice(0, 3).join(', ')}, ..., ${list.slice(-2).join(', ')}`;
    }
}

function setTokens(type) {
    const map = {
        short: { start: 1024, step: 1024, max: 8192 },
        medium: { start: 1024, step: 1024, max: 32768 },
        long: { start: 1024, step: 1024, max: 65536 },
        full: { start: 1024, step: 2048, max: 131072 }
    };
    const cfg = map[type];
    document.getElementById('input-start').value = cfg.start;
    document.getElementById('input-step').value = cfg.step;
    document.getElementById('input-max').value = cfg.max;
    updatePreview();
}

function resetForm() {
    document.getElementById('bench-name').value = '';
    document.getElementById('model-path').value = '/mnt/ssd/models/Qwen3.6-27B';
    document.getElementById('output-tokens').value = '128';
    document.getElementById('input-start').value = 1024;
    document.getElementById('input-step').value = 1024;
    document.getElementById('input-max').value = 65536;
    document.getElementById('auto-optimize').checked = true;
    updatePreview();
}

// 绑定预览更新事件
document.addEventListener('DOMContentLoaded', () => {
    ['input-start', 'input-step', 'input-max'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', updatePreview);
    });
    
    // 引擎选择变化时切换配置面板
    document.getElementById('engine-select').addEventListener('change', updateEngineConfig);
    
    updatePreview();
    updateEngineConfig();
});

function updateEngineConfig() {
    const select = document.getElementById('engine-select');
    const engines = Array.from(select.selectedOptions).map(o => o.value);
    const hint = document.getElementById('engine-config-hint');
    
    // 隐藏所有配置面板
    document.getElementById('config-lmdeploy').style.display = 'none';
    document.getElementById('config-vllm').style.display = 'none';
    document.getElementById('config-llama_cpp').style.display = 'none';
    
    if (engines.length === 0) {
        hint.textContent = '(请选择引擎)';
        return;
    }
    
    // 显示选中引擎的配置面板
    engines.forEach(engine => {
        const panel = document.getElementById(`config-${engine}`);
        if (panel) panel.style.display = 'grid';
    });
    
    if (engines.length === 1) {
        const names = { lmdeploy: 'LMDeploy (TurboMind)', vllm: 'vLLM', llama_cpp: 'llama.cpp' };
        hint.textContent = `(${names[engines[0]]})`;
    } else {
        hint.textContent = `(已选 ${engines.length} 个引擎)`;
    }
}

function getEngineConfig(engine) {
    if (engine === 'lmdeploy') {
        return {
            tp: parseInt(document.getElementById('cfg-lmdeploy-tp').value) || 2,
            max_batch_size: parseInt(document.getElementById('cfg-lmdeploy-batch').value) || 8,
            dtype: document.getElementById('cfg-lmdeploy-dtype').value,
            max_prefill_token_num: parseInt(document.getElementById('cfg-lmdeploy-prefill').value) || 8192,
            cuda_devices: document.getElementById('cfg-lmdeploy-cuda').value || '0,2',
        };
    } else if (engine === 'vllm') {
        return {
            tp: parseInt(document.getElementById('cfg-vllm-tp').value) || 2,
            dtype: document.getElementById('cfg-vllm-dtype').value,
            gpu_memory_utilization: parseFloat(document.getElementById('cfg-vllm-gpu-mem').value) || 0.9,
            kv_cache_dtype: document.getElementById('cfg-vllm-kv-dtype').value,
            cuda_devices: document.getElementById('cfg-vllm-cuda').value || '0,2',
        };
    } else if (engine === 'llama_cpp') {
        return {
            n_gpu_layers: parseInt(document.getElementById('cfg-llamacpp-ngl').value) || 999,
            batch_size: parseInt(document.getElementById('cfg-llamacpp-batch').value) || 512,
            session_len: parseInt(document.getElementById('cfg-llamacpp-ctx').value) || 32768,
            cuda_devices: document.getElementById('cfg-llamacpp-cuda').value || '0',
        };
    }
    return {};
}

async function startBench() {
    const name = document.getElementById('bench-name').value || 'Untitled Benchmark';
    const modelPath = document.getElementById('model-path').value;
    const outputTokens = parseInt(document.getElementById('output-tokens').value) || 128;
    const autoOptimize = document.getElementById('auto-optimize').checked;

    const start = parseInt(document.getElementById('input-start').value) || 1024;
    const step = parseInt(document.getElementById('input-step').value) || 1024;
    const max = parseInt(document.getElementById('input-max').value) || 65536;

    const engineSelect = document.getElementById('engine-select');
    const engines = Array.from(engineSelect.selectedOptions).map(o => o.value);
    if (engines.length === 0) { alert('请选择至少一个引擎'); return; }

    // 收集每个引擎的独立配置
    const engineConfigs = {};
    engines.forEach(engine => {
        engineConfigs[engine] = getEngineConfig(engine);
    });

    const progressCard = document.getElementById('progress-card');
    const progressInfo = document.getElementById('progress-info');
    const progressFill = document.getElementById('progress-fill');
    progressCard.style.display = 'block';
    progressInfo.textContent = '正在启动测试...';
    progressFill.style.width = '10%';

    try {
        const resp = await fetch('/api/sessions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                name, model_path: modelPath, engines,
                configs: [],
                input_tokens_start: start,
                input_tokens_step: step,
                input_tokens_max: max,
                output_tokens: outputTokens,
                auto_optimize: autoOptimize,
                engine_configs: engineConfigs
            })
        });
        const data = await resp.json();
        const sessionId = data.session_id;
        progressInfo.textContent = `测试已启动 (Session #${sessionId}), 正在后台运行...`;
        progressFill.style.width = '30%';

        // 轮询进度
        pollProgress(sessionId);
    } catch (e) {
        progressInfo.textContent = `错误: ${e.message}`;
        progressFill.style.width = '0%';
    }
}

async function pollProgress(sessionId) {
    const progressInfo = document.getElementById('progress-info');
    const progressFill = document.getElementById('progress-fill');

    const check = async () => {
        try {
            const resp = await fetch(`/api/sessions/${sessionId}/results`);
            const results = await resp.json();
            if (results.length > 0) {
                progressInfo.textContent = `已完成 ${results.length} 个测试点...`;
                progressFill.style.width = `${Math.min(30 + results.length * 2, 90)}%`;
            }

            const sess = await fetch('/api/sessions');
            const sessions = await sess.json();
            const s = sessions.find(x => x.id === sessionId);
            if (s && s.status === 'completed') {
                progressInfo.textContent = '测试完成!';
                progressFill.style.width = '100%';
                setTimeout(() => {
                    showPage('visualize');
                    loadVizSessions();
                }, 1000);
                return;
            }
            setTimeout(check, 5000);
        } catch (e) {
            progressInfo.textContent = `轮询错误: ${e.message}`;
        }
    };
    check();
}

async function loadHistory() {
    const tbody = document.getElementById('history-table');
    const empty = document.getElementById('history-empty');
    try {
        const resp = await fetch('/api/sessions');
        const sessions = await resp.json();
        if (sessions.length === 0) {
            tbody.innerHTML = '';
            empty.style.display = 'block';
            return;
        }
        empty.style.display = 'none';
        tbody.innerHTML = sessions.map(s => `
            <tr>
                <td>${s.id}</td>
                <td>${s.name}</td>
                <td>${s.model_path.split('/').pop()}</td>
                <td>${s.engine}</td>
                <td><span class="badge badge-${s.status}">${s.status}</span></td>
                <td>${new Date(s.created_at).toLocaleString()}</td>
                <td>
                    <button class="btn btn-outline" style="padding:4px 10px;font-size:12px;" onclick="viewSession(${s.id})">查看</button>
                    <button class="btn btn-danger" style="padding:4px 10px;font-size:12px;" onclick="deleteSession(${s.id})">删除</button>
                </td>
            </tr>
        `).join('');
    } catch (e) {
        tbody.innerHTML = `<tr><td colspan="7">加载失败: ${e.message}</td></tr>`;
    }
}

async function loadVizSessions() {
    const select = document.getElementById('viz-session-select');
    try {
        const resp = await fetch('/api/sessions');
        const sessions = await resp.json();
        select.innerHTML = '<option value="">-- 选择测试会话 --</option>' +
            sessions.map(s => `<option value="${s.id}">#${s.id} ${s.name} (${s.status})</option>`).join('');
    } catch (e) {
        select.innerHTML = '<option>加载失败</option>';
    }
}

async function loadViz(sessionId) {
    if (!sessionId) {
        document.getElementById('viz-content').style.display = 'none';
        document.getElementById('viz-empty').style.display = 'block';
        return;
    }

    document.getElementById('viz-content').style.display = 'block';
    document.getElementById('viz-empty').style.display = 'none';

    // 加载数据
    const [chartData, comparisons, recommendation] = await Promise.all([
        fetch(`/api/sessions/${sessionId}/chart`).then(r => r.json()),
        fetch(`/api/sessions/${sessionId}/comparisons`).then(r => r.json()),
        fetch(`/api/sessions/${sessionId}/recommendation`).then(r => r.json()),
    ]);

    // 过滤异常数据点
    const filterOutliers = (data, maxSpeed = 100000) => {
        return data.filter(p => p.y > 0 && p.y < maxSpeed && isFinite(p.y));
    };

    Object.keys(chartData.datasets).forEach(label => {
        chartData.datasets[label].prefill_speed = filterOutliers(chartData.datasets[label].prefill_speed, 100000);
        chartData.datasets[label].decode_speed = filterOutliers(chartData.datasets[label].decode_speed, 100000);
        chartData.datasets[label].prefill_time = chartData.datasets[label].prefill_time.filter(p => p.y > 0 && p.y < 1000 && isFinite(p.y));
        chartData.datasets[label].decode_time = chartData.datasets[label].decode_time.filter(p => p.y > 0 && p.y < 1000 && isFinite(p.y));
    });

    // 销毁旧图表
    Object.values(charts).forEach(c => c.destroy());
    charts = {};

    const labels = chartData.labels;
    const colors = [
        '#3b82f6', '#22c55e', '#f59e0b', '#ef4444',
        '#8b5cf6', '#ec4899', '#14b8a6', '#f97316'
    ];

    const commonOptions = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: 'top', labels: { color: '#94a3b8' } } },
        scales: {
            x: { 
                type: 'linear',
                position: 'bottom',
                title: { display: true, text: 'Input Tokens', color: '#94a3b8' },
                grid: { color: '#334155' }, 
                ticks: { color: '#94a3b8' } 
            },
            y: { grid: { color: '#334155' }, ticks: { color: '#94a3b8' } },
        },
    };

    // Prefill Speed
    charts.prefillSpeed = new Chart(document.getElementById('chart-prefill-speed'), {
        type: 'scatter',
        data: {
            datasets: labels.map((label, i) => ({
                label,
                data: chartData.datasets[label].prefill_speed,
                borderColor: colors[i % colors.length],
                backgroundColor: colors[i % colors.length] + '20',
                showLine: true,
                tension: 0.3,
                pointRadius: 4,
            }))
        },
        options: { ...commonOptions, plugins: { ...commonOptions.plugins, title: { display: true, text: 'Prefill Speed (tokens/s)', color: '#f1f5f9' } } }
    });

    // Prefill Time
    charts.prefillTime = new Chart(document.getElementById('chart-prefill-time'), {
        type: 'scatter',
        data: {
            datasets: labels.map((label, i) => ({
                label,
                data: chartData.datasets[label].prefill_time,
                borderColor: colors[i % colors.length],
                backgroundColor: colors[i % colors.length] + '20',
                showLine: true,
                tension: 0.3,
                pointRadius: 4,
            }))
        },
        options: { ...commonOptions, plugins: { ...commonOptions.plugins, title: { display: true, text: 'Prefill Time (s)', color: '#f1f5f9' } } }
    });

    // Decode Speed
    charts.decodeSpeed = new Chart(document.getElementById('chart-decode-speed'), {
        type: 'scatter',
        data: {
            datasets: labels.map((label, i) => ({
                label,
                data: chartData.datasets[label].decode_speed,
                borderColor: colors[i % colors.length],
                backgroundColor: colors[i % colors.length] + '20',
                showLine: true,
                tension: 0.3,
                pointRadius: 4,
            }))
        },
        options: { ...commonOptions, plugins: { ...commonOptions.plugins, title: { display: true, text: 'Decode Speed (tokens/s)', color: '#f1f5f9' } } }
    });

    // Decode Time
    charts.decodeTime = new Chart(document.getElementById('chart-decode-time'), {
        type: 'scatter',
        data: {
            datasets: labels.map((label, i) => ({
                label,
                data: chartData.datasets[label].decode_time,
                borderColor: colors[i % colors.length],
                backgroundColor: colors[i % colors.length] + '20',
                showLine: true,
                tension: 0.3,
                pointRadius: 4,
            }))
        },
        options: { ...commonOptions, plugins: { ...commonOptions.plugins, title: { display: true, text: 'Decode Time (s)', color: '#f1f5f9' } } }
    });

    // Comparison grid
    const grid = document.getElementById('comparison-grid');
    grid.innerHTML = comparisons.map(c => `
        <div class="comparison-card">
            <div class="metric">${getMetricLabel(c.metric)}</div>
            <div class="winner">Winner: ${c.winner}</div>
            <div class="improvement">+${c.improvement_pct}% vs ${c.config_a_label === c.winner ? c.config_b_label : c.config_a_label}</div>
        </div>
    `).join('');

    // Recommendation
    document.getElementById('recommendation-text').textContent = recommendation.recommendation || '暂无建议';
}

function getMetricLabel(m) {
    const map = {
        'prefill_speed': 'Prefill 速度',
        'decode_speed': 'Decode 速度',
        'max_context_length': '最大上下文',
    };
    return map[m] || m;
}

async function viewSession(id) {
    showPage('visualize');
    await loadVizSessions();
    document.getElementById('viz-session-select').value = id;
    loadViz(id);
}

async function deleteSession(id) {
    if (!confirm('确定删除此测试记录?')) return;
    await fetch(`/api/sessions/${id}`, { method: 'DELETE' });
    loadHistory();
}

async function importData() {
    const filePath = document.getElementById('import-path').value;
    const name = document.getElementById('import-name').value;
    const modelPath = document.getElementById('import-model').value;
    const engine = document.getElementById('import-engine').value;
    const configLabel = document.getElementById('import-config-label').value;

    try {
        const resp = await fetch('/api/import', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                file_path: filePath, name, model_path: modelPath,
                engine, config_label: configLabel
            })
        });
        const data = await resp.json();
        alert(`导入成功! Session ID: ${data.session_id}`);
        showPage('visualize');
    } catch (e) {
        alert(`导入失败: ${e.message}`);
    }
}

// ============ Engine Configuration ============

let currentEngineTab = 'lmdeploy';
let currentParamsTab = 'lmdeploy';
let allEngineParams = {};

async function loadEngineStatus() {
    const container = document.getElementById('engine-status-list');
    try {
        const resp = await fetch('/api/engines/status');
        const status = await resp.json();
        
        const names = { lmdeploy: 'LMDeploy', vllm: 'vLLM', llama_cpp: 'llama.cpp' };
        const icons = { lmdeploy: '🚀', vllm: '⚡', llama_cpp: '🦙' };
        
        container.innerHTML = Object.entries(status).map(([engine, info]) => `
            <div class="engine-status-item ${info.available ? 'available' : 'unavailable'}">
                <div class="icon">${icons[engine] || '⚙️'}</div>
                <div class="info">
                    <div class="name">${names[engine] || engine}</div>
                    <div class="path">${info.available ? info.path : info.error}</div>
                </div>
            </div>
        `).join('');
    } catch (e) {
        container.innerHTML = `<div class="loading">加载失败: ${e.message}</div>`;
    }
}

async function loadAllEngineParams() {
    try {
        const resp = await fetch('/api/engines/params/all');
        allEngineParams = await resp.json();
        renderParamsTable(currentParamsTab);
    } catch (e) {
        document.getElementById('engine-params-container').innerHTML = 
            `<div class="loading">加载失败: ${e.message}</div>`;
    }
}

function renderParamsTable(engine) {
    const params = allEngineParams[engine] || [];
    const container = document.getElementById('engine-params-container');
    
    if (params.length === 0) {
        container.innerHTML = '<div class="loading">暂无参数数据</div>';
        return;
    }
    
    const categoryNames = {
        parallelism: '并行',
        memory: '内存',
        batching: '批处理',
        precision: '精度',
        network: '网络',
        logging: '日志',
        other: '其他'
    };
    
    container.innerHTML = `
        <table class="params-table">
            <thead>
                <tr>
                    <th>参数</th>
                    <th>类型</th>
                    <th>默认值</th>
                    <th>分类</th>
                    <th>说明</th>
                </tr>
            </thead>
            <tbody>
                ${params.map(p => `
                    <tr>
                        <td><span class="param-name">${p.cli_arg}</span></td>
                        <td><span class="param-type">${p.type}</span></td>
                        <td><span class="param-default">${p.default !== null && p.default !== '' ? p.default : '-'}</span></td>
                        <td><span class="category-badge category-${p.category}">${categoryNames[p.category] || p.category}</span></td>
                        <td><span class="param-desc">${p.description || '-'}</span></td>
                    </tr>
                `).join('')}
            </tbody>
        </table>
    `;
    
    document.getElementById('params-engine-name').textContent = 
        `(${engine === 'lmdeploy' ? 'LMDeploy' : engine === 'vllm' ? 'vLLM' : 'llama.cpp'})`;
}

function showEngineTab(engine) {
    currentEngineTab = engine;
    document.querySelectorAll('#page-engines .tabs .tab-btn').forEach((btn, i) => {
        const engines = ['lmdeploy', 'vllm', 'llama_cpp'];
        btn.classList.toggle('active', engines[i] === engine);
    });
    loadEngineEnv(engine);
}

function showParamsTab(engine) {
    currentParamsTab = engine;
    const tabs = document.querySelectorAll('#page-engines .card:last-child .tabs .tab-btn');
    const engines = ['lmdeploy', 'vllm', 'llama_cpp'];
    tabs.forEach((btn, i) => btn.classList.toggle('active', engines[i] === engine));
    renderParamsTable(engine);
}

async function loadEngineEnv(engine) {
    try {
        const resp = await fetch(`/api/engines/${engine}/env`);
        const data = await resp.json();
        
        document.getElementById('env-executable-path').value = data.executable_path || '';
        document.getElementById('env-extra-paths').value = data.extra_paths || '';
        
        const envVars = data.env_vars || {};
        document.getElementById('env-vars').value = Object.entries(envVars)
            .map(([k, v]) => `${k}=${v}`).join('\n');
    } catch (e) {
        console.error('Load engine env failed:', e);
    }
}

async function saveEngineEnv() {
    const envVarsText = document.getElementById('env-vars').value;
    const envVars = {};
    envVarsText.split('\n').forEach(line => {
        const idx = line.indexOf('=');
        if (idx > 0) {
            envVars[line.substring(0, idx).trim()] = line.substring(idx + 1).trim();
        }
    });
    
    const data = {
        executable_path: document.getElementById('env-executable-path').value || null,
        extra_paths: document.getElementById('env-extra-paths').value || null,
        env_vars: envVars
    };
    
    try {
        const resp = await fetch(`/api/engines/${currentEngineTab}/env`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });
        const result = await resp.json();
        alert(`配置已保存: ${result.engine}`);
    } catch (e) {
        alert(`保存失败: ${e.message}`);
    }
}

async function testEngineEnv() {
    try {
        const resp = await fetch(`/api/engines/${currentEngineTab}/check`);
        const result = await resp.json();
        
        if (result.available) {
            alert(`✅ 引擎可用\n路径: ${result.path}`);
        } else {
            alert(`❌ 引擎不可用\n原因: ${result.error}`);
        }
    } catch (e) {
        alert(`检测失败: ${e.message}`);
    }
}

async function scanEnginePath() {
    const select = document.getElementById('env-executable-select');
    select.innerHTML = '<option value="">正在扫描...</option>';
    
    try {
        const resp = await fetch(`/api/engines/${currentEngineTab}/scan`);
        const data = await resp.json();
        const paths = data.paths || [];
        
        if (paths.length === 0) {
            select.innerHTML = '<option value="">未找到可执行文件</option>';
            return;
        }
        
        select.innerHTML = '<option value="">-- 选择扫描结果 --</option>' +
            paths.map(p => `<option value="${p.path}" data-source="${p.source}">
                ${p.path} (${p.source})
            </option>`).join('');
        
        // 自动选择第一个
        if (paths.length > 0) {
            select.selectedIndex = 1;
            document.getElementById('env-executable-path').value = paths[0].path;
        }
    } catch (e) {
        select.innerHTML = `<option value="">扫描失败: ${e.message}</option>`;
    }
}

function onPathSelect(selectEl) {
    const selected = selectEl.selectedOptions[0];
    if (selected && selected.value) {
        document.getElementById('env-executable-path').value = selected.value;
    }
}

// 初始化
showPage('new');
