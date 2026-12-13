/**
 * BEDROCK Alexa-Style Voice & Chat Assistant Client Controller
 * Uses Web Speech API (SpeechRecognition + SpeechSynthesis) backed by /api/chat.
 */
(function (global) {
  class BedrockVoiceAssistant {
    constructor(options) {
      this.onStateChange = options.onStateChange || function () {};
      this.onMessage = options.onMessage || function () {};
      this.onToolResult = options.onToolResult || function () {};
      this.getDefaultCity = options.getDefaultCity || function () { return "Mumbai"; };
      this.getMode = options.getMode || function () { return "driver"; };
      this.speakEnabled = true;
      this.listening = false;
      this.recognition = null;

      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SpeechRec) {
        this.recognition = new SpeechRec();
        this.recognition.continuous = false;
        this.recognition.interimResults = false;
        this.recognition.lang = "en-US";

        this.recognition.onstart = () => {
          this.listening = true;
          this.onStateChange("listening", "Listening... speak your EV question");
        };
        this.recognition.onresult = (event) => {
          const transcript = event.results?.[0]?.[0]?.transcript || "";
          this.listening = false;
          if (transcript.trim()) {
            this.ask(transcript.trim(), true);
          } else {
            this.onStateChange("idle", "Ready for voice or text command");
          }
        };
        this.recognition.onerror = (event) => {
          this.listening = false;
          this.onStateChange("idle", `Mic unavailable (${event.error}) — type below or click a prompt`);
        };
        this.recognition.onend = () => {
          if (this.listening) {
            this.listening = false;
            this.onStateChange("idle", "Ready for voice or text command");
          }
        };
      }
    }

    isSpeechRecognitionSupported() {
      return Boolean(this.recognition);
    }

    toggleListening() {
      if (!this.recognition) {
        this.onStateChange("idle", "Browser voice mic blocked/unsupported — type or pick a quick prompt");
        return false;
      }
      if (this.listening) {
        this.recognition.stop();
        this.listening = false;
        this.onStateChange("idle", "Mic stopped");
        return false;
      }
      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
      this.recognition.start();
      return true;
    }

    setSpeakEnabled(flag) {
      this.speakEnabled = Boolean(flag);
      if (!this.speakEnabled && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    }

    speak(text) {
      if (!this.speakEnabled || !("speechSynthesis" in window) || !text) return;
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.04;
      utter.pitch = 1.0;
      utter.onstart = () => this.onStateChange("speaking", "Speaking BEDROCK briefing...");
      utter.onend = () => this.onStateChange("idle", "Ready for voice or text command");
      utter.onerror = () => this.onStateChange("idle", "Ready for voice or text command");
      window.speechSynthesis.speak(utter);
    }

    async ask(queryText, autoSpeak = true) {
      const q = (queryText || "").trim();
      if (!q) return;

      this.onMessage({ role: "user", text: q });
      this.onStateChange("thinking", "BEDROCK agent analyzing grid & stations...");

      try {
        const resp = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query: q,
            language: "English",
            default_city: this.getDefaultCity(),
            mode: this.getMode(),
          }),
        });
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status}`);
        }
        const data = await resp.json();
        const agentName = data.trace?.[0]?.agent || "BEDROCK Agent";

        this.onMessage({
          role: "assistant",
          text: data.reply || "No response received.",
          speechText: data.speech_text || data.reply,
          agentName: `${agentName} // ${data.engine === "gemini" ? "GEMINI" : "RULE-BASED DEMO"}`,
          engine: data.engine,
        });

        if (data.tool_result) {
          this.onToolResult(data.tool_result, agentName, data.trace?.[0]?.inputs || {});
        }

        if (autoSpeak && this.speakEnabled) {
          this.speak(data.speech_text || data.reply);
        } else {
          this.onStateChange("idle", `Answered via ${agentName}`);
        }
      } catch (err) {
        this.onMessage({
          role: "assistant",
          text: `Unable to reach BEDROCK API: ${err.message}`,
          agentName: "System",
        });
        this.onStateChange("idle", "Error contacting agent");
      }
    }
  }

  global.BedrockVoiceAssistant = BedrockVoiceAssistant;
})(window);
