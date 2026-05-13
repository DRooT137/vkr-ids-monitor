// ============================================================
//  app.js — Frontend для IDS Monitor
// ============================================================

const API = {
    status:    '/api/status',
    liveStart: '/api/live/start',
    liveStop:  '/api/live/stop',
    livePoll:  '/api/live/poll',
    simStep:   '/api/sim/step',
    simReset:  '/api/sim/reset',
    compare:   '/api/compare',
    upload:    '/api/upload',
};

const state = {
    liveTimer: null,
    simTimer:  null,
    charts: {},
};

// ============================================================
// УТИЛИТЫ
// ============================================================
function $(sel) { return document.querySelector(sel); }
function $$(sel) { return document.querySelectorAll(sel); }

function getModelParams() {
    return {
        rf:   $('#model-rf').checked,
        xgb:  $('#model-xgb').checked,
        ae:   $('#model-ae').checked,
        lstm: $('#model-lstm').checked,
    };
}

function formatNumber(n) {
    return n.toLocaleString('ru-RU');
}

// ============================================================
// ТАБЫ
// ============================================================
$$('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
        const target = tab.dataset.tab;
        $$('.tab').forEach(t => t.classList.remove('active'));
        $$('.tab-content').forEach(c => c.classList.remove('active'));
        tab.classList.add('active');
        $(`#tab-${target}`).classList.add('active');
    });
});

// ============================================================
// СТАТУС ПРИ ЗАГРУЗКЕ
// ============================================================
async function loadStatus() {
    try {
        const res = await fetch(API.status);
        const data = await res.json();

        $('#badge-scapy').textContent = `Scapy: ${data.scapy_available ? '✅' : '❌'}`;
        $('#badge-scapy').style.background = data.scapy_available
            ? 'rgba(59,178,115,0.3)' : 'rgba(232,72,85,0.3)';

        $('#badge-root').textContent = `Root: ${data.is_root ? '✅' : '❌'}`;
        $('#badge-root').style.background = data.is_root
            ? 'rgba(59,178,115,0.3)' : 'rgba(232,72,85,0.3)';

        $('#info-features').textContent = data.features_count;
        $('#info-ae-thr').textContent = data.ae_threshold.toFixed(4);
        $('#info-lstm-thr').textContent = data.lstm_threshold.toFixed(4);
        $('#upload-features-count').textContent = data.features_count;

        // Заполнить список интерфейсов
        const sel = $('#interface-select');
        data.interfaces.forEach(iface => {
            const opt = document.createElement('option');
            opt.value = iface;
            opt.textContent = iface;
            sel.appendChild(opt);
        });

        // Предупреждения
        if (!data.scapy_available) {
            $('#live-warning').classList.remove('hidden');
            $('#live-warning').classList.add('error');
            $('#live-warning').innerHTML = `
                ❌ <strong>Scapy не установлен!</strong><br>
                Установи: <code>pip install scapy</code> и <code>sudo apt-get install libpcap-dev</code><br>
                Запусти: <code>sudo $(which python) app_flask.py</code>
            `;
        } else if (!data.is_root) {
            $('#live-warning').classList.remove('hidden');
            $('#live-warning').innerHTML = `
                ⚠️ <strong>Без прав root захват невозможен!</strong><br>
                Перезапусти: <code>sudo $(which python) app_flask.py</code>
            `;
        }
    } catch (e) {
        console.error('Status error:', e);
    }
}

// ============================================================
// LIVE CAPTURE
// ============================================================
$('#btn-live-start').addEventListener('click', async () => {
    const iface = $('#interface-select').value;
    try {
        const res = await fetch(API.liveStart, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({interface: iface}),
        });
        const data = await res.json();
        if (data.error) {
            alert('Ошибка: ' + data.error);
            return;
        }

        $('#btn-live-start').disabled = true;
        $('#btn-live-stop').disabled = false;
        $('#live-status').classList.add('live');
        $('#live-status').textContent = 'LIVE';

        // Запускаем polling
        state.liveTimer = setInterval(pollLive, 2000);
    } catch (e) {
        alert('Не удалось запустить захват: ' + e.message);
    }
});

$('#btn-live-stop').addEventListener('click', async () => {
    await fetch(API.liveStop, {method: 'POST'});
    $('#btn-live-start').disabled = false;
    $('#btn-live-stop').disabled = true;
    $('#live-status').classList.remove('live');
    $('#live-status').textContent = '';

    if (state.liveTimer) {
        clearInterval(state.liveTimer);
        state.liveTimer = null;
    }
});

async function pollLive() {
    const params = new URLSearchParams(getModelParams());
    try {
        const res = await fetch(API.livePoll + '?' + params);
        const data = await res.json();

        $('#live-flows').textContent  = formatNumber(data.total);
        $('#live-packets').textContent = formatNumber(data.packets);
        $('#live-attacks').textContent = formatNumber(data.attacks);
        $('#live-rate').textContent    = data.rate + '%';
        $('#live-active').textContent  = data.active;

        updateLiveChart(data.history);
        updateLivePie(data.history);
        updateLiveTable(data.history);
    } catch (e) {
        console.error('Poll error:', e);
    }
}

function updateLiveChart(history) {
    const last = history.slice(-50);
    const ctx = $('#live-chart').getContext('2d');

    if (!state.charts.live) {
        state.charts.live = new Chart(ctx, {
            type: 'line',
            data: {
                labels: last.map((_, i) => i),
                datasets: [{
                    label: 'Атака (1) / Норма (0)',
                    data: last.map(h => h.ensemble),
                    borderColor: '#E84855',
                    backgroundColor: 'rgba(232,72,85,0.1)',
                    tension: 0.3,
                    pointRadius: 4,
                    pointBackgroundColor: last.map(h =>
                        h.ensemble ? '#E84855' : '#3BB273'),
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { min: -0.2, max: 1.2,
                          ticks: { stepSize: 1, callback: v => v === 1 ? 'Атака' : v === 0 ? 'Норма' : '' } }
                }
            }
        });
    } else {
        state.charts.live.data.labels = last.map((_, i) => i);
        state.charts.live.data.datasets[0].data = last.map(h => h.ensemble);
        state.charts.live.data.datasets[0].pointBackgroundColor =
            last.map(h => h.ensemble ? '#E84855' : '#3BB273');
        state.charts.live.update('none');
    }
}

function updateLivePie(history) {
    const attacks = history.filter(h => h.ensemble === 1).length;
    const normal = history.length - attacks;
    const ctx = $('#live-pie').getContext('2d');

    if (!state.charts.livePie) {
        state.charts.livePie = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['Нормальные', 'Атаки'],
                datasets: [{
                    data: [normal, attacks],
                    backgroundColor: ['#3BB273', '#E84855'],
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: 'bottom' } }
            }
        });
    } else {
        state.charts.livePie.data.datasets[0].data = [normal, attacks];
        state.charts.livePie.update('none');
    }
}

function updateLiveTable(history) {
    const tbody = $('#live-table tbody');
    const recent = history.slice(-15).reverse();
    tbody.innerHTML = recent.map(h => `
        <tr class="${h.ensemble ? 'attack' : ''}">
            <td>${h.time}</td>
            <td><code>${h.src}</code></td>
            <td><code>${h.dst}</code></td>
            <td>${h.proto}</td>
            <td>${badge(h.RF)}</td>
            <td>${badge(h.XGB)}</td>
            <td>${badge(h.AE)}</td>
            <td>${badge(h.LSTM)}</td>
            <td>${badge(h.ensemble, true)}</td>
        </tr>
    `).join('');
}

function badge(val, bold) {
    if (val === undefined) return '—';
    const cls = val ? 'attack' : 'normal';
    const text = val ? 'A' : 'N';
    return `<span class="cell-badge ${cls}"${bold ? ' style="font-weight:700"' : ''}>${text}</span>`;
}

// ============================================================
// СИМУЛЯЦИЯ
// ============================================================
$('#btn-sim-start').addEventListener('click', () => {
    $('#btn-sim-start').disabled = true;
    $('#btn-sim-stop').disabled = false;
    state.simTimer = setInterval(simStep, 1000);
    simStep();
});

$('#btn-sim-stop').addEventListener('click', () => {
    $('#btn-sim-start').disabled = false;
    $('#btn-sim-stop').disabled = true;
    if (state.simTimer) {
        clearInterval(state.simTimer);
        state.simTimer = null;
    }
});

$('#btn-sim-reset').addEventListener('click', async () => {
    await fetch(API.simReset, {method: 'POST'});
    $('#sim-total').textContent = 0;
    $('#sim-attacks').textContent = 0;
    $('#sim-rate').textContent = '0.0%';
    $('#sim-fpr').textContent = '0.0%';
    $('#sim-table tbody').innerHTML = '';
    if (state.charts.sim) state.charts.sim.destroy();
    if (state.charts.simPie) state.charts.simPie.destroy();
    state.charts.sim = state.charts.simPie = null;
});

async function simStep() {
    const batch = parseInt($('#sim-batch').value);
    try {
        const res = await fetch(API.simStep, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({batch, ...getModelParams()}),
        });
        const data = await res.json();

        $('#sim-total').textContent   = formatNumber(data.total);
        $('#sim-attacks').textContent = formatNumber(data.attacks);
        $('#sim-rate').textContent    = data.rate + '%';
        $('#sim-fpr').textContent     = data.fpr + '%';

        updateSimChart(data.history);
        updateSimPie(data.history);
        updateSimTable(data.history);
    } catch (e) {
        console.error('Sim error:', e);
    }
}

function updateSimChart(history) {
    const last = history.slice(-50);
    const ctx = $('#sim-chart').getContext('2d');

    if (!state.charts.sim) {
        state.charts.sim = new Chart(ctx, {
            type: 'line',
            data: {
                labels: last.map((_, i) => i),
                datasets: [{
                    label: 'Предсказание',
                    data: last.map(h => h.ensemble),
                    borderColor: '#E84855',
                    backgroundColor: 'rgba(232,72,85,0.1)',
                    tension: 0.3,
                    pointBackgroundColor: last.map(h =>
                        h.ensemble ? '#E84855' : '#3BB273'),
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: { y: { min: -0.2, max: 1.2 } }
            }
        });
    } else {
        state.charts.sim.data.labels = last.map((_, i) => i);
        state.charts.sim.data.datasets[0].data = last.map(h => h.ensemble);
        state.charts.sim.data.datasets[0].pointBackgroundColor =
            last.map(h => h.ensemble ? '#E84855' : '#3BB273');
        state.charts.sim.update('none');
    }
}

function updateSimPie(history) {
    const attacks = history.filter(h => h.ensemble === 1).length;
    const normal = history.length - attacks;
    const ctx = $('#sim-pie').getContext('2d');

    if (!state.charts.simPie) {
        state.charts.simPie = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['Нормальные', 'Атаки'],
                datasets: [{
                    data: [normal, attacks],
                    backgroundColor: ['#3BB273', '#E84855'],
                }]
            },
            options: {
                responsive: true, maintainAspectRatio: false,
                plugins: { legend: { position: 'bottom' } }
            }
        });
    } else {
        state.charts.simPie.data.datasets[0].data = [normal, attacks];
        state.charts.simPie.update('none');
    }
}

function updateSimTable(history) {
    const tbody = $('#sim-table tbody');
    const recent = history.slice(-10).reverse();
    tbody.innerHTML = recent.map(h => `
        <tr class="${h.ensemble ? 'attack' : ''}">
            <td>${h.time}</td>
            <td>${badge(h.true)}</td>
            <td>${badge(h.RF)}</td>
            <td>${badge(h.XGB)}</td>
            <td>${badge(h.AE)}</td>
            <td>${badge(h.LSTM)}</td>
            <td>${badge(h.ensemble, true)}</td>
        </tr>
    `).join('');
}

// ============================================================
// ЗАГРУЗКА ФАЙЛА
// ============================================================
$('#btn-upload').addEventListener('click', async () => {
    const file = $('#csv-file').files[0];
    if (!file) {
        alert('Выбери файл');
        return;
    }

    const fd = new FormData();
    fd.append('file', file);
    const m = getModelParams();
    Object.keys(m).forEach(k => fd.append(k, m[k]));

    $('#btn-upload').disabled = true;
    $('#btn-upload').textContent = '⏳ Анализирую...';

    try {
        const res = await fetch(API.upload, { method: 'POST', body: fd });
        const data = await res.json();

        if (data.error) {
            alert('Ошибка: ' + data.error);
            return;
        }

        $('#upload-results').classList.remove('hidden');
        $('#upload-total').textContent   = formatNumber(data.rows);
        $('#upload-attacks').textContent = formatNumber(data.ensemble.attacks);
        $('#upload-percent').textContent = data.ensemble.percent + '%';

        const modelsDiv = $('#upload-models');
        modelsDiv.innerHTML = Object.entries(data.models).map(([name, r]) => `
            <div class="metric-card">
                <div class="metric-label">${name}</div>
                <div class="metric-value">${formatNumber(r.attacks)}</div>
                <div class="metric-label">${r.percent}% атак</div>
            </div>
        `).join('');
    } catch (e) {
        alert('Ошибка анализа: ' + e.message);
    } finally {
        $('#btn-upload').disabled = false;
        $('#btn-upload').textContent = '🚀 Загрузить и проанализировать';
    }
});

// ============================================================
// СРАВНЕНИЕ МОДЕЛЕЙ
// ============================================================
$('#btn-compare').addEventListener('click', async () => {
    const n = parseInt($('#compare-n').value);
    $('#btn-compare').disabled = true;
    $('#btn-compare').textContent = '⏳ Тестирую...';

    try {
        const res = await fetch(API.compare, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({n, ...getModelParams()}),
        });
        const data = await res.json();

        $('#compare-results').classList.remove('hidden');

        const tbody = $('#compare-table tbody');
        tbody.innerHTML = data.results.map(r => `
            <tr>
                <td><strong>${r.model}</strong></td>
                <td>${r.f1.toFixed(4)}</td>
                <td>${r.auc.toFixed(4)}</td>
                <td>${r.fpr.toFixed(4)}</td>
            </tr>
        `).join('');

        // Chart
        const ctx = $('#compare-chart').getContext('2d');
        if (state.charts.compare) state.charts.compare.destroy();
        state.charts.compare = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: data.results.map(r => r.model),
                datasets: [
                    { label: 'F1',  data: data.results.map(r => r.f1),  backgroundColor: '#2E86AB' },
                    { label: 'AUC', data: data.results.map(r => r.auc), backgroundColor: '#3BB273' },
                    { label: 'FPR', data: data.results.map(r => r.fpr), backgroundColor: '#E84855' },
                ]
            },
            options: {
                responsive: true, maintainAspectRatio: false,
                plugins: { title: { display: true, text: 'Сравнение моделей' } },
                scales: { y: { beginAtZero: true, max: 1 } }
            }
        });
    } catch (e) {
        alert('Ошибка: ' + e.message);
    } finally {
        $('#btn-compare').disabled = false;
        $('#btn-compare').textContent = '🚀 Запустить';
    }
});

// ============================================================
// СТАРТ
// ============================================================
loadStatus();
