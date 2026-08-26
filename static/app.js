document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("rag-form");
    const roleSelect = document.getElementById("role-select");
    const queryInput = document.getElementById("query-input");
    const submitBtn = document.getElementById("submit-btn");
    const resultsSection = document.getElementById("results");
    const errorAlert = document.getElementById("error-alert");
    
    const answerText = document.getElementById("answer-text");
    const generationMode = document.getElementById("generation-mode");
    const metaRole = document.getElementById("meta-role");
    const evidenceList = document.getElementById("evidence-list");

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const query = queryInput.value.strip ? queryInput.value.strip() : queryInput.value;
        const role = roleSelect.value;
        
        if (!query) return;

        // Reset state
        errorAlert.style.display = "none";
        submitBtn.disabled = true;
        submitBtn.textContent = "Asking...";
        
        try {
            const response = await fetch("/api/ask", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ q: query, role: role })
            });

            if (!response.ok) {
                throw new Error(`API error: ${response.status} ${response.statusText}`);
            }

            const data = await response.json();
            displayResults(data);
        } catch (error) {
            console.error("Fetch error:", error);
            errorAlert.textContent = `Error: ${error.message}. Please check if the backend server is running.`;
            errorAlert.style.display = "block";
            resultsSection.style.display = "none";
        } finally {
            submitBtn.disabled = false;
            submitBtn.textContent = "Ask";
        }
    });

    function displayResults(data) {
        // Show container
        resultsSection.style.display = "block";

        // Display main answers
        answerText.textContent = data.answer;
        generationMode.textContent = data.generation_mode;
        
        // Style badge based on mode
        generationMode.className = "mode-badge";
        const modeLower = data.generation_mode.toLowerCase();
        if (modeLower.includes("gemini")) {
            generationMode.classList.add("mode-gemini");
        } else if (modeLower.includes("refusal")) {
            generationMode.classList.add("mode-refusal");
        } else {
            generationMode.classList.add("mode-fallback");
        }

        // Set metadata role name
        const roleNames = {
            "support": "Customer Support Officer",
            "compliance": "Compliance Manager"
        };
        metaRole.textContent = roleNames[data.role] || data.role;

        // Populate evidence list
        evidenceList.innerHTML = "";
        if (!data.sources || data.sources.length === 0) {
            evidenceList.innerHTML = "<p class='muted'>No authorized evidence was retrieved.</p>";
            return;
        }

        data.sources.forEach(src => {
            const card = document.createElement("div");
            card.className = "evidence-card";
            
            // Format retrieved label
            const retrieversLabel = src.retrievers.join(" · ");
            
            card.innerHTML = `
                <div class="evidence-header">
                    <span class="evidence-title">Policy: ${escapeHtml(src.title)}</span>
                    <span class="evidence-meta">${escapeHtml(src.id)} | RRF: ${src.rrf_score.toFixed(4)} | ${escapeHtml(retrieversLabel)}</span>
                </div>
                <pre class="evidence-text">${escapeHtml(src.text)}</pre>
            `;
            evidenceList.appendChild(card);
        });
    }

    function escapeHtml(unsafe) {
        return unsafe
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }
});
