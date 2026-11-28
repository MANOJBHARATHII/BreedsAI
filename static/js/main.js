/* ═══════════════════════════════════════════════════════════════
   BreedsAI — Main JavaScript
   ═══════════════════════════════════════════════════════════════ */

// ── Theme Toggle ─────────────────────────────────────────────────
function toggleTheme() {
  const html = document.documentElement;
  const icon = document.getElementById('themeIcon');
  const current = html.getAttribute('data-theme');
  const next = current === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  localStorage.setItem('theme', next);
  if (icon) {
    icon.className = next === 'dark' ? 'fa-solid fa-moon' : 'fa-solid fa-sun';
  }
}

(function initTheme() {
  const saved = localStorage.getItem('theme') || 'dark';
  document.documentElement.setAttribute('data-theme', saved);
  const icon = document.getElementById('themeIcon');
  if (icon) icon.className = saved === 'dark' ? 'fa-solid fa-moon' : 'fa-solid fa-sun';
})();

// ── Sidebar ────────────────────────────────────────────────────
function toggleSidebar() {
  const sidebar  = document.getElementById('sidebar');
  const overlay  = document.getElementById('sidebarOverlay');
  if (!sidebar) return;
  sidebar.classList.toggle('open');
  overlay.classList.toggle('show');
}

function closeSidebar() {
  const sidebar  = document.getElementById('sidebar');
  const overlay  = document.getElementById('sidebarOverlay');
  if (!sidebar) return;
  sidebar.classList.remove('open');
  overlay.classList.remove('show');
}

// ── Flash auto-dismiss ─────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.flash').forEach(el => {
    setTimeout(() => {
      el.style.transition = 'opacity 0.4s, transform 0.4s';
      el.style.opacity = '0';
      el.style.transform = 'translateX(60px)';
      setTimeout(() => el.remove(), 400);
    }, 4500);
  });
});

// ── Spinner ────────────────────────────────────────────────────
function showSpinner(msg = 'Running AI analysis...') {
  const overlay = document.getElementById('spinnerOverlay');
  const msgEl   = document.getElementById('spinnerMsg');
  if (overlay) {
    if (msgEl) msgEl.textContent = msg;
    overlay.classList.add('show');
  }
}

function hideSpinner() {
  const overlay = document.getElementById('spinnerOverlay');
  if (overlay) overlay.classList.remove('show');
}

// ── Markdown Bold Parser ──────────────────────────────────────
function parseBold(text) {
  return text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
}

// ── Predict Page ───────────────────────────────────────────────
function initPredictPage() {
  const fileInput   = document.getElementById('fileInput');
  const uploadZone  = document.getElementById('uploadZone');
  const previewArea = document.getElementById('previewArea');
  const previewImg  = document.getElementById('previewImg');
  const previewName = document.getElementById('previewName');
  const predictBtn  = document.getElementById('predictBtn');
  const resultCard  = document.getElementById('resultCard');
  const resetBtn    = document.getElementById('resetBtn');

  if (!fileInput) return;

  // Drag-and-drop
  uploadZone.addEventListener('dragover', e => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
  });
  uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
  });
  uploadZone.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  function handleFile(file) {
    if (!file.type.startsWith('image/')) {
      alert('Please select a valid image file.');
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      previewName.textContent = file.name;
      previewArea.style.display = 'block';
      uploadZone.style.display = 'none';
      predictBtn.disabled = false;
      resultCard.style.display = 'none';
    };
    reader.readAsDataURL(file);
  }

  // Reset
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      fileInput.value = '';
      previewArea.style.display = 'none';
      uploadZone.style.display = 'block';
      resultCard.style.display = 'none';
      predictBtn.disabled = true;
    });
  }

  // Predict
  if (predictBtn) {
    predictBtn.addEventListener('click', async () => {
      if (!fileInput.files[0]) return;

      showSpinner('Analyzing image with AI model...');

      const formData = new FormData();
      formData.append('image', fileInput.files[0]);

      try {
        const res = await fetch('/predict', {
          method: 'POST',
          body: formData
        });
        const data = await res.json();
        hideSpinner();

        if (data.error) {
          // Show the actual error message — not just a generic alert
          const errBox = document.getElementById('errorBox');
          if (errBox) {
            errBox.textContent = data.error;
            errBox.style.display = 'block';
            errBox.scrollIntoView({ behavior: 'smooth' });
          } else {
            alert(data.error);
          }
          return;
        }

        // Hide error box if it was showing
        const errBox = document.getElementById('errorBox');
        if (errBox) errBox.style.display = 'none';

        // Populate result
        document.getElementById('resultBreed').textContent    = data.breed;
        document.getElementById('resultCategory').textContent = data.category;
        document.getElementById('resultDate').textContent     = data.datetime;

        // Category badge
        const catBadge = document.getElementById('resultCategoryBadge');
        catBadge.textContent = data.category;
        catBadge.className = 'badge badge-' + data.category.toLowerCase();

        // Confidence ring
        setConfRing(data.confidence);

        // AI Explanation
        const aiDiv = document.getElementById('aiContent');
        if (aiDiv) {
          aiDiv.innerHTML = parseBold(data.ai_explanation || 'No AI explanation available.');
        }

        resultCard.style.display = 'block';
        resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
      } catch (err) {
        hideSpinner();
        alert('Prediction failed. Please try again.');
      }
    });
  }
}

// Confidence Ring SVG
function setConfRing(percent) {
  const ring = document.getElementById('ringFill');
  const text = document.getElementById('ringText');
  if (!ring) return;
  const r = 34;
  const circ = 2 * Math.PI * r;
  const dash = (percent / 100) * circ;
  ring.style.strokeDasharray  = `${dash} ${circ}`;
  ring.style.strokeDashoffset = '0';
  if (text) text.textContent = percent.toFixed(1) + '%';
}

// ── History Page ───────────────────────────────────────────────
function initHistoryPage() {
  // Delete prediction
  document.querySelectorAll('.delete-btn').forEach(btn => {
    btn.addEventListener('click', async function () {
      if (!confirm('Delete this prediction?')) return;
      const id   = this.dataset.id;
      const card = this.closest('.history-item');
      try {
        const res = await fetch(`/history/delete/${id}`, { method: 'POST' });
        const data = await res.json();
        if (data.success && card) {
          card.style.transition = 'all 0.3s ease';
          card.style.opacity = '0';
          card.style.transform = 'scale(0.9)';
          setTimeout(() => card.remove(), 300);
        }
      } catch (e) {
        alert('Delete failed.');
      }
    });
  });
}

// ── Chatbot Page ───────────────────────────────────────────────
function initChatbot() {
  const input   = document.getElementById('chatInput');
  const sendBtn = document.getElementById('sendBtn');
  const window_ = document.getElementById('chatMessages');
  const clearBtn= document.getElementById('clearChatBtn');

  if (!input) return;

  scrollChat();

  async function sendMessage() {
    const msg = input.value.trim();
    if (!msg) return;

    appendBubble('user', msg);
    input.value = '';
    input.focus();

    // Typing indicator
    const typingId = appendTyping();

    try {
      const res = await fetch('/chatbot/send', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: msg })
      });
      const data = await res.json();
      removeTyping(typingId);
      appendBubble('assistant', data.reply || 'Sorry, no reply.');
    } catch (e) {
      removeTyping(typingId);
      appendBubble('assistant', 'Connection error. Please try again.');
    }
  }

  sendBtn.addEventListener('click', sendMessage);
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  if (clearBtn) {
    clearBtn.addEventListener('click', async () => {
      if (!confirm('Clear all chat history?')) return;
      await fetch('/chatbot/clear', { method: 'POST' });
      window_.innerHTML = '';
      appendBubble('assistant',
        "Chat cleared! 🌟 I'm your AI animal expert. Ask me anything about animals, breeds, care, or health!");
    });
  }

  function appendBubble(role, text) {
    const isUser = role === 'user';
    const div = document.createElement('div');
    div.className = `chat-bubble ${role}`;
    div.innerHTML = `
      <div class="bubble-avatar">
        ${isUser ? (window.userName || 'U') : '<i class="fa-solid fa-paw"></i>'}
      </div>
      <div class="bubble-text">${parseBold(text)}</div>
    `;
    window_.appendChild(div);
    scrollChat();
    return div;
  }

  function appendTyping() {
    const id = 'typing-' + Date.now();
    const div = document.createElement('div');
    div.className = 'chat-bubble assistant';
    div.id = id;
    div.innerHTML = `
      <div class="bubble-avatar"><i class="fa-solid fa-paw"></i></div>
      <div class="bubble-text">
        <div class="typing-dots">
          <span></span><span></span><span></span>
        </div>
      </div>
    `;
    window_.appendChild(div);
    scrollChat();
    return id;
  }

  function removeTyping(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
  }

  function scrollChat() {
    if (window_) window_.scrollTop = window_.scrollHeight;
  }
}

// ── Chart.js helpers (dashboard) ──────────────────────────────
function initDashboardCharts() {
  const chartDefaults = {
    responsive: true,
    plugins: {
      legend: {
        labels: { color: getComputedStyle(document.documentElement)
          .getPropertyValue('--text-2').trim(), font: { family: 'DM Sans' } }
      },
      tooltip: { bodyFont: { family: 'DM Sans' } }
    }
  };

  // Daily predictions chart
  const actEl = document.getElementById('activityChart');
  if (actEl) {
    const labels = JSON.parse(actEl.dataset.labels || '[]');
    const data   = JSON.parse(actEl.dataset.values || '[]');
    new Chart(actEl, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Predictions',
          data,
          backgroundColor: 'rgba(108,99,255,0.4)',
          borderColor: '#6c63ff',
          borderWidth: 2,
          borderRadius: 6,
        }]
      },
      options: {
        ...chartDefaults,
        scales: {
          y: {
            ticks: { color: '#9090b0', font: { family: 'DM Sans' } },
            grid:  { color: 'rgba(255,255,255,0.04)' }
          },
          x: {
            ticks: { color: '#9090b0', font: { family: 'DM Sans' } },
            grid:  { display: false }
          }
        }
      }
    });
  }

  // Category doughnut
  const catEl = document.getElementById('categoryChart');
  if (catEl) {
    const labels = JSON.parse(catEl.dataset.labels || '[]');
    const data   = JSON.parse(catEl.dataset.values || '[]');
    new Chart(catEl, {
      type: 'doughnut',
      data: {
        labels,
        datasets: [{
          data,
          backgroundColor: [
            'rgba(108,99,255,0.7)',
            'rgba(247,37,133,0.7)',
            'rgba(76,201,240,0.7)',
            'rgba(245,158,11,0.7)',
            'rgba(239,68,68,0.7)',
            'rgba(16,185,129,0.7)',
          ],
          borderWidth: 2,
          borderColor: 'transparent'
        }]
      },
      options: {
        ...chartDefaults,
        cutout: '70%'
      }
    });
  }

  // Confidence trend line
  const confEl = document.getElementById('confidenceChart');
  if (confEl) {
    const labels = JSON.parse(confEl.dataset.labels || '[]');
    const data   = JSON.parse(confEl.dataset.values || '[]');
    new Chart(confEl, {
      type: 'line',
      data: {
        labels,
        datasets: [{
          label: 'Confidence %',
          data,
          borderColor: '#4cc9f0',
          backgroundColor: 'rgba(76,201,240,0.08)',
          pointBackgroundColor: '#4cc9f0',
          pointRadius: 4,
          fill: true,
          tension: 0.4
        }]
      },
      options: {
        ...chartDefaults,
        scales: {
          y: {
            min: 0, max: 100,
            ticks: { color: '#9090b0', font: { family: 'DM Sans' } },
            grid: { color: 'rgba(255,255,255,0.04)' }
          },
          x: {
            ticks: { color: '#9090b0', font: { family: 'DM Sans' } },
            grid: { display: false }
          }
        }
      }
    });
  }
}

// ── Init all pages ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initPredictPage();
  initHistoryPage();
  initChatbot();
  initDashboardCharts();
});