// admin.js — Endgame Sensei admin dashboard

const API = "http://localhost:8000";

// Chart.js default overrides to match the dark theme
Chart.defaults.color = "#6B8099";
Chart.defaults.borderColor = "#283D52";
Chart.defaults.font.family = "'Space Grotesk', sans-serif";


// ── Build one learning-curve chart ────────────────────────────────────
function renderChart(canvasId, metaId, emptyId, rows, color) {
    const emptyEl = document.getElementById(emptyId);
    const metaEl  = document.getElementById(metaId);

    if (rows.length === 0) {
        emptyEl.classList.remove("hidden");
        document.getElementById(canvasId).style.display = "none";
        return;
    }

    metaEl.textContent = `${rows.length} episodes`;

    const labels = rows.map(r => r.episode);
    const values = rows.map(r => r.avg_reward);

    new Chart(document.getElementById(canvasId), {
        type: "line",
        data: {
            labels: labels,
            datasets: [{
                label: "Avg reward",
                data: values,
                borderColor: color,
                backgroundColor: color + "22",
                borderWidth: 2,
                pointRadius: rows.length > 50 ? 0 : 3,
                tension: 0.3,
                fill: true,
            }]
        },
        options: {
            responsive: true,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: "Episode" } },
                y: { title: { display: true, text: "Avg reward" } }
            }
        }
    });
}


// ── Fetch and render one policy ────────────────────────────────────────
async function loadPolicy(policy, canvasId, metaId, emptyId, color) {
    const res  = await fetch(`${API}/evals/${policy}`);
    const rows = await res.json();
    renderChart(canvasId, metaId, emptyId, rows, color);
}


// ── Games log ──────────────────────────────────────────────────────────
async function loadGames() {
    document.getElementById("emptyGames").textContent =
        "Games endpoint not yet implemented. Add GET /games to main.py.";
}


// ── Bootstrap ──────────────────────────────────────────────────────────
async function init() {
    await Promise.all([
        loadPolicy("random",    "chartRandom",    "metaRandom",    "emptyRandom",    "#C8364A"),
        loadPolicy("stockfish", "chartStockfish", "metaStockfish", "emptyStockfish", "#2E8B72"),
        loadPolicy("rl",        "chartRL",        "metaRL",        "emptyRL",        "#5B6FD4"),
    ]);

    loadGames();
}

init();