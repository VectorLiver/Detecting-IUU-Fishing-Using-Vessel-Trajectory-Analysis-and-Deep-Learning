document.addEventListener('DOMContentLoaded', async () => {
    try {
        const response = await fetch('/api/analytics');
        if (!response.ok) throw new Error('Failed to fetch analytics');
        const data = await response.json();


        renderTable(data.metrics);
        renderShapChart(data.shap);
        renderROCChart(data.roc);
        
        // Populate Top Counters
        if (data.counts) {
            document.getElementById('countNormal').textContent = data.counts.normal;
            document.getElementById('countSuspicious').textContent = data.counts.suspicious;
        }
        
        // Populate Enforcement Hub (The 5 Research Pillars)
        populateEnforcementHub(data);

    } catch (error) {
        console.error('Error loading dashboard:', error);
    }
});

function renderTable(metrics) {
    const tbody = document.querySelector('#metricsTable tbody');
    tbody.innerHTML = ''; // Clear existing
    metrics.forEach(m => {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${m.Model}</td>
            <td>${(m.Accuracy * 100).toFixed(1)}%</td>
            <td>${m['F1 Score'].toFixed(3)}</td>
            <td>${m.Precision.toFixed(3)}</td>
            <td>${m.Recall.toFixed(3)}</td>
        `;
        tbody.appendChild(row);
    });
}





function populateEnforcementHub(res) {
    try {
        const research = res.research;
        if (!research) return;

        // 1. Ghost Vessel Analysis
        const ghostCount = document.getElementById('ghostCount');
        if (ghostCount && research.ghost_vessels) {
            ghostCount.textContent = research.ghost_vessels.confirmed_dark_vessels;
        }
        
        const ghostBar = document.getElementById('ghostBar');
        if (ghostBar && research.ghost_vessels) {
            ghostBar.style.width = `${research.ghost_vessels.detection_gap_percentage}%`;
        }
        
        // 2. Coopering
        const rendCount = document.getElementById('rendezvousCount');
        if (rendCount && research.coopering_network) {
            rendCount.textContent = research.coopering_network.active_rendezvous;
        }
        
        // 4. Physics
        const physicsStatus = document.getElementById('physicsStatus');
        if (physicsStatus && research.physics_check) {
            physicsStatus.textContent = `Identity Spoofing Detected: ${research.physics_check.identity_spoofing_rate}%`;
        }

        // 5. MPA Leaderboard
        const mpaBody = document.getElementById('mpaLeaderboard');
        if (mpaBody && research.mpa_violations) {
            mpaBody.innerHTML = research.mpa_violations.map(v => `
                <tr>
                    <td>${v.class}</td>
                    <td class="text-red">${v.violations}</td>
                    <td><span class="status-badge ${v.violations > 30 ? 'status-suspicious' : 'status-normal'}">${v.violations > 30 ? 'Critical' : 'Moderate'}</span></td>
                </tr>
            `).join('');
        }

        // 6. Live Enforcement Feed
        const feed = document.getElementById('enforcementLog');
        if (feed) {
            const events = [
                { time: "12m ago", text: "Ghost Vessel detected in Sector 4", color: "red" },
                { time: "45m ago", text: "Rendezvous intercepted by CG", color: "blue" },
                { time: "2h ago", text: "Physics Anomaly in Vessel V-882", color: "yellow" },
                { time: "3h ago", text: "Satellite SAR gap confirmed", color: "red" }
            ];
            feed.innerHTML = events.map(e => `
                <div class="feed-item">
                    <span class="dot ${e.color}"></span>
                    <small>${e.time}</small>
                    <p>${e.text}</p>
                </div>
            `).join('');
        }
    } catch (e) {
        console.warn("Research Hub population error:", e);
    }
}

async function predictRisk() {
    const speed = document.getElementById('predSpeed').value;
    const turning = document.getElementById('predTurning').value;
    const ais_disabled = document.getElementById('predAIS').value;
    const output = document.getElementById('predictionResult');
    
    output.innerHTML = '<div>Analyzing Kinetic Intent...</div>';
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ speed, turning, ais_disabled, distance_shore: 150 })
        });
        
        const res = await response.json();
        
        output.className = 'prediction-output result';
        output.innerHTML = `
            <div class="status-badge ${res.illegal ? 'status-suspicious' : 'status-normal'}">
                ${res.illegal ? '🚩 SUSPICIOUS INTENT' : '✅ NORMAL TRANSIT'}
            </div>
            <h3>Confidence: ${(res.confidence * 100).toFixed(1)}%</h3>
            <p style="color: var(--text-dim); margin-top: 10px;">${res.recommendation}</p>
        `;
    } catch (err) {
        output.innerHTML = '<div class="text-red">Model offline. Check server logs.</div>';
    }
}
