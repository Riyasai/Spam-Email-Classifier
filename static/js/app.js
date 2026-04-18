/* ════════════════════════════════════════════════════════════
   SpamShield — Frontend JavaScript
   Handles classification API calls, UI state, and animations
   ════════════════════════════════════════════════════════════ */

// ── State ──────────────────────────────────────────────────
let selectedModel = "naive_bayes";

// ── Example Messages ───────────────────────────────────────
const examples = {
    spam1: "CONGRATULATIONS!!! You've been selected as a WINNER of our $5,000 cash prize! Click the link below to claim your reward NOW before it expires. Act fast, this offer won't last! http://claim-prize-now.com",
    spam2: "Buy premium medications at 90% discount! No prescription needed. Viagra, Cialis, and more shipped directly to your door. Limited time offer - ORDER NOW and get FREE shipping! Visit www.cheapmeds.biz",
    ham1: "Hey team, just a reminder that our project meeting has been rescheduled to 3 PM tomorrow in Conference Room B. Please bring your progress reports. See you there!",
    ham2: "Hey! Are you free this weekend? Thinking of checking out that new restaurant downtown. Let me know if you're interested and I'll make a reservation for Saturday evening.",
};

// ── DOM Ready ──────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    // Model selector
    document.querySelectorAll(".model-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            document.querySelectorAll(".model-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            selectedModel = btn.dataset.model;
        });
    });

    // Character count
    const textarea = document.getElementById("messageInput");
    const charCount = document.getElementById("charCount");
    textarea.addEventListener("input", () => {
        charCount.textContent = `${textarea.value.length} characters`;
    });

    // Enter key (Ctrl+Enter to submit)
    textarea.addEventListener("keydown", (e) => {
        if (e.ctrlKey && e.key === "Enter") {
            classifyMessage();
        }
    });

    // Scroll-based header shadow
    window.addEventListener("scroll", () => {
        const header = document.getElementById("header");
        header.style.boxShadow =
            window.scrollY > 20 ? "0 4px 30px rgba(0,0,0,0.3)" : "none";
    });

    // Intersection Observer for scroll animations
    const observer = new IntersectionObserver(
        (entries) => {
            entries.forEach((entry) => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("animate-in");
                }
            });
        },
        { threshold: 0.1 }
    );

    document.querySelectorAll(".step-card, .metric-card, .tech-item").forEach((el) => {
        el.style.opacity = "0";
        el.style.transform = "translateY(20px)";
        el.style.transition = "opacity 0.5s ease, transform 0.5s ease";
        observer.observe(el);
    });

    // Add animation class styles
    const style = document.createElement("style");
    style.textContent = `.animate-in { opacity: 1 !important; transform: translateY(0) !important; }`;
    document.head.appendChild(style);
});

// ── Load Example ───────────────────────────────────────────
function loadExample(key) {
    const textarea = document.getElementById("messageInput");
    textarea.value = examples[key];
    textarea.dispatchEvent(new Event("input"));
    textarea.focus();

    // Subtle highlight animation
    textarea.style.borderColor = "var(--accent-primary)";
    setTimeout(() => {
        textarea.style.borderColor = "";
    }, 1000);
}

// ── Clear Input ────────────────────────────────────────────
function clearInput() {
    const textarea = document.getElementById("messageInput");
    textarea.value = "";
    textarea.dispatchEvent(new Event("input"));
    document.getElementById("resultsPanel").classList.add("hidden");
    textarea.focus();
}

// ── Classify Message ───────────────────────────────────────
async function classifyMessage() {
    const textarea = document.getElementById("messageInput");
    const message = textarea.value.trim();

    if (!message) {
        // Shake animation on empty input
        textarea.style.animation = "shake 0.4s ease";
        textarea.style.borderColor = "var(--red)";
        setTimeout(() => {
            textarea.style.animation = "";
            textarea.style.borderColor = "";
        }, 500);
        return;
    }

    const btn = document.getElementById("btnClassify");
    btn.classList.add("loading");
    btn.disabled = true;

    try {
        const response = await fetch("/api/classify", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message: message,
                model: selectedModel,
            }),
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.error || "Classification failed");
        }

        const data = await response.json();
        displayResults(data);
    } catch (error) {
        alert("Error: " + error.message);
    } finally {
        btn.classList.remove("loading");
        btn.disabled = false;
    }
}

// ── Display Results ────────────────────────────────────────
function displayResults(data) {
    const panel = document.getElementById("resultsPanel");
    const header = document.getElementById("resultHeader");
    const icon = document.getElementById("resultIcon");
    const label = document.getElementById("resultLabel");
    const badge = document.getElementById("resultBadge");

    // Update header
    const isSpam = data.prediction === "spam";
    header.className = `result-header ${isSpam ? "spam" : "ham"}`;
    icon.textContent = isSpam ? "🚫" : "✅";
    label.textContent = isSpam ? "Spam Detected" : "Safe Message";
    badge.textContent = `${data.confidence}% confidence`;

    // Update confidence bars with animation
    const hamBar = document.getElementById("hamBar");
    const spamBar = document.getElementById("spamBar");
    const hamValue = document.getElementById("hamValue");
    const spamValue = document.getElementById("spamValue");

    // Reset bars first
    hamBar.style.width = "0%";
    spamBar.style.width = "0%";

    // Animate after a tick
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            hamBar.style.width = `${data.ham_probability}%`;
            spamBar.style.width = `${data.spam_probability}%`;
        });
    });

    hamValue.textContent = `${data.ham_probability}%`;
    spamValue.textContent = `${data.spam_probability}%`;

    // Update meta info
    const modelNames = {
        naive_bayes: "Multinomial Naive Bayes",
        svm: "Linear SVM (Support Vector Machine)",
    };
    document.getElementById("metaModel").textContent =
        modelNames[data.model_used] || data.model_used;
    document.getElementById("metaPreprocessed").textContent =
        data.preprocessed_text || "—";

    // Show panel
    panel.classList.remove("hidden");

    // Scroll to results
    panel.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ── Shake animation (injected) ─────────────────────────────
const shakeStyles = document.createElement("style");
shakeStyles.textContent = `
    @keyframes shake {
        0%, 100% { transform: translateX(0); }
        20% { transform: translateX(-6px); }
        40% { transform: translateX(6px); }
        60% { transform: translateX(-4px); }
        80% { transform: translateX(4px); }
    }
`;
document.head.appendChild(shakeStyles);
