function sendMessage() {
  let input = document.getElementById("user-input");
  let message = input.value.trim();

  if (message === "") return;

  let chatBox = document.getElementById("chat-box");

  chatBox.innerHTML += `<div class="user">${message}</div>`;
  input.value = "";

  let typingDiv = document.createElement("div");
  typingDiv.className = "bot";
  typingDiv.innerText = "Typing...";
  chatBox.appendChild(typingDiv);

  fetch("/ask", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({ message: message, explain: true })
  })
    .then(response => response.json())
    .then(data => {
      console.log("📥 Response data:", data);
      console.log("📥 Explanation structure:", data.explanation);
      
      typingDiv.remove();
      chatBox.innerHTML += `<div class="message bot">${data.reply}</div>`;

      if (data.explanation && data.explanation.explanations) {
        console.log("✅ Explanation found. Number of entries:", data.explanation.explanations.length);
        
        let expl = data.explanation;
        let container = document.createElement('div');
        container.className = 'message explanation';
        container.innerHTML = `<div class="label">Explanation</div>`;

        if (expl.summary) {
          container.innerHTML += `<div class="explanation-summary">${expl.summary}</div>`;
        }

        expl.explanations.forEach((e, idx) => {
          console.log(`📋 Processing explanation entry ${idx}:`, e);
          
          let entry = document.createElement('div');
          entry.className = 'explanation-entry';
          let html = `<div class="doc-number">Doc ${e.doc_index+1} — score: ${ (e.score||0).toFixed(3) }</div>`;
          html += `<div class="doc-content">${e.doc}</div>`;

          const positiveTokens = Array.isArray(e.top_positive_tokens) ? e.top_positive_tokens : [];
          const negativeTokens = Array.isArray(e.top_negative_tokens) ? e.top_negative_tokens : [];

          console.log(`  Positive tokens (${positiveTokens.length}):`, positiveTokens);
          console.log(`  Negative tokens (${negativeTokens.length}):`, negativeTokens);

          if (positiveTokens.length) {
            html += `<div class="doc-influencers"><strong>Positive tokens:</strong> ` + positiveTokens.map(t=>`${t[0]} (${t[1].toFixed(3)})`).join(', ') + `</div>`;
            console.log("  ✅ Added positive tokens to HTML");
          } else {
            console.log("  ⚠️ No positive tokens to display");
          }
          
          if (negativeTokens.length) {
            html += `<div class="doc-influencers"><strong>Negative tokens:</strong> ` + negativeTokens.map(t=>`${t[0]} (${t[1].toFixed(3)})`).join(', ') + `</div>`;
            console.log("  ✅ Added negative tokens to HTML");
          } else {
            console.log("  ⚠️ No negative tokens to display");
          }

          entry.innerHTML = html;
          container.appendChild(entry);
        });

        chatBox.appendChild(container);
        console.log("✅ Explanation block added to chat");
      } else {
        console.log("❌ No explanation data found in response");
      }

      chatBox.scrollTop = chatBox.scrollHeight;
      speak(data.reply);
    })
    .catch(error => {
      typingDiv.innerText = "⚠️ Error connecting to server";
      console.error(error);
    });
}


// 🎤 Voice Input
function startVoice() {
  if (!('webkitSpeechRecognition' in window)) {
    alert("Voice not supported in this browser");
    return;
  }

  let recognition = new webkitSpeechRecognition();
  recognition.lang = "en-US";
  recognition.start();

  recognition.onresult = function (event) {
    let text = event.results[0][0].transcript;
    document.getElementById("user-input").value = text;
  };
}

let preferredTtsVoice = null;

function initSpeechVoices() {
  if (!('speechSynthesis' in window)) {
    console.warn("Speech Synthesis not supported in this browser");
    return;
  }

  const voices = speechSynthesis.getVoices();
  if (!voices.length) {
    console.log("Waiting for speech voices to load...");
    return;
  }

  preferredTtsVoice = voices.find(v => v.lang.startsWith('en') && v.default) || voices.find(v => v.lang.startsWith('en')) || voices[0];
  console.log("✅ Speech voices loaded", voices.map(v => `${v.name} (${v.lang})`));
  console.log("✅ Preferred TTS voice:", preferredTtsVoice ? `${preferredTtsVoice.name} (${preferredTtsVoice.lang})` : 'none');
}

if ('speechSynthesis' in window) {
  window.speechSynthesis.onvoiceschanged = initSpeechVoices;
  document.addEventListener('DOMContentLoaded', initSpeechVoices);
}


// 🔊 Voice Output
function speak(text) {
  if (!('speechSynthesis' in window)) {
    console.error("❌ Speech Synthesis not supported in this browser");
    return;
  }

  try {
    speechSynthesis.cancel();
    speechSynthesis.resume();

    let plainText = text.replace(/<[^>]*>/g, '').trim();
    if (plainText.length > 500) {
      plainText = plainText.substring(0, 500) + "...";
    }

    const speech = new SpeechSynthesisUtterance(plainText);
    if (preferredTtsVoice) {
      speech.voice = preferredTtsVoice;
    }
    speech.rate = 1;
    speech.pitch = 1;
    speech.volume = 1;

    speech.onstart = () => console.log("🔊 Speaking...");
    speech.onend = () => console.log("✅ Speech finished");
    speech.onerror = (error) => console.error("❌ Speech error:", error);

    speechSynthesis.speak(speech);
  } catch (error) {
    console.error("❌ Error in speak function:", error);
  }
}

// Quick prompt buttons
function applyQuickPrompt(prompt) {
  document.getElementById("user-input").value = prompt;
  sendMessage();
}

// Clear chat button
function clearChat() {
  let chatBox = document.getElementById("chat-box");
  chatBox.innerHTML = "";
  document.getElementById("user-input").value = "";
  let statusChip = document.getElementById("status-chip");
  if (statusChip) statusChip.textContent = "Ready to help";
}

// ⛔ Stop Button
function stopSpeech() {
  speechSynthesis.cancel();
}