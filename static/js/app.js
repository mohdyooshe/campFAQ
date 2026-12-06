document.addEventListener("DOMContentLoaded", () => {
    const chatMessages = document.getElementById("chat-messages");
    const chatForm = document.getElementById("chat-form");
    const questionInput = document.getElementById("question-input");
    const sendBtn = document.getElementById("send-btn");
    const clearChatBtn = document.getElementById("clear-chat-btn");
    const loadingIndicator = document.getElementById("loading-indicator");
    const errorBanner = document.getElementById("error-banner");

    // Preserve initial welcome block so Clear Chat can cleanly restore it
    const welcomeMarkup = chatMessages.innerHTML;

    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function showError(message) {
        errorBanner.textContent = message;
        errorBanner.classList.remove("hidden");
    }

    function clearError() {
        errorBanner.textContent = "";
        errorBanner.classList.add("hidden");
    }

    function setLoading(isLoading) {
        loadingIndicator.classList.toggle("hidden", !isLoading);
        questionInput.disabled = isLoading;
        sendBtn.disabled = isLoading;
    }

    function appendMessage(role, text, sources = []) {
        const wrapper = document.createElement("div");
        wrapper.className = `message ${role === "user" ? "user-message" : "bot-message"}`;

        const avatar = document.createElement("div");
        avatar.className = `avatar ${role === "user" ? "user-avatar" : "bot-avatar"}`;
        avatar.setAttribute("aria-hidden", "true");
        avatar.textContent = role === "user" ? "You" : "AI";

        const body = document.createElement("div");
        body.className = "message-body";

        const bubble = document.createElement("div");
        bubble.className = "message-bubble";
        bubble.textContent = text;
        body.appendChild(bubble);

        if (role === "bot" && Array.isArray(sources) && sources.length > 0) {
            const sourcesBox = document.createElement("div");
            sourcesBox.className = "sources-box";

            const title = document.createElement("div");
            title.className = "sources-title";
            title.textContent = "Sources:";
            sourcesBox.appendChild(title);

            const list = document.createElement("ul");
            list.className = "sources-list";

            sources.forEach((src) => {
                const li = document.createElement("li");
                li.className = "source-pill";
                li.textContent = `${src.filename} - Page ${src.page}`;
                list.appendChild(li);
            });

            sourcesBox.appendChild(list);
            body.appendChild(sourcesBox);
        }

        wrapper.appendChild(avatar);
        wrapper.appendChild(body);
        chatMessages.appendChild(wrapper);
        scrollToBottom();
    }

    async function sendQuestion(question) {
        const trimmed = question.trim();
        if (!trimmed) {
            return;
        }

        clearError();
        appendMessage("user", trimmed);
        questionInput.value = "";
        setLoading(true);

        try {
            const response = await fetch("/api/chat", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({ question: trimmed }),
            });

            const data = await response.json();

            if (!response.ok) {
                showError(data.error || "An error occurred while fetching the answer.");
                return;
            }

            appendMessage("bot", data.answer, data.sources || []);
        } catch (_err) {
            showError("Network error: Could not connect to the KJSIT FAQ server.");
        } finally {
            setLoading(false);
            questionInput.focus();
        }
    }

    function bindSuggestionChips() {
        const chips = chatMessages.querySelectorAll(".suggestion-chip");
        chips.forEach((chip) => {
            chip.addEventListener("click", () => {
                sendQuestion(chip.textContent);
            });
        });
    }

    chatForm.addEventListener("submit", (event) => {
        event.preventDefault();
        sendQuestion(questionInput.value);
    });

    clearChatBtn.addEventListener("click", () => {
        clearError();
        chatMessages.innerHTML = welcomeMarkup;
        bindSuggestionChips();
        questionInput.focus();
    });

    bindSuggestionChips();
});
