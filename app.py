import os
import sys
import json
import sqlite3
import urllib.request
import urllib.error
import webbrowser
import threading
import time
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string

APP_NAME = "Nova AI - Autonomous Personal Assistant"
DATABASE_NAME = "nova_assistant.db"
DEFAULT_MODEL = "gemini-2.5-flash"
PORT = int(os.environ.get("PORT", "5055"))

app = Flask(__name__)
# Use a private deployment secret; local development gets a temporary random key.
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or os.urandom(32).hex()

class AssistantDatabase:
    """Manages SQLite tables for assistant conversation history, tasks, and notes."""
    def __init__(self, db_path=DATABASE_NAME):
        self.db_path = db_path
        self.init_db()

    def get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self):
        with self.get_conn() as conn:
            cur = conn.cursor()
            # Chat history logs
            cur.execute("""
                CREATE TABLE IF NOT EXISTS conversation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    intent TEXT DEFAULT 'general',
                    timestamp TEXT NOT NULL
                )
            """)
            # To-Do Tasks
            cur.execute("""
                CREATE TABLE IF NOT EXISTS assistant_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_text TEXT NOT NULL,
                    priority TEXT DEFAULT 'Medium',
                    is_completed INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
            """)
            # Personal Notes & Memories
            cur.execute("""
                CREATE TABLE IF NOT EXISTS assistant_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()

db_manager = AssistantDatabase()

class CognitiveBrain:
    """Handles natural language understanding, built-in productivity tools and Gemini API."""
    
    ASSISTANT_SYSTEM_PROMPT = (
        "You are 'Nova AI', a world-class, proactive, articulate, and friendly Personal AI Assistant. "
        "You help users manage tasks, organize schedules, write code, formulate plans, brainstorm ideas, "
        "and converse fluently in both English and Telugu. Provide concise, well-structured, formatted responses."
    )

    @staticmethod
    def query_assistant(prompt: str, history: list, api_key: str = "", model_name: str = DEFAULT_MODEL):
        clean_key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        
        # 1. First, check if the prompt can trigger instant assistant tools locally
        local_tool_res = CognitiveBrain.handle_local_intent(prompt)
        if local_tool_res:
            return local_tool_res, False, "tool_action"

        # 2. If user provided a Gemini API Key, execute online LLM inference
        if clean_key:
            try:
                endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={clean_key}"
                formatted_contents = []
                for msg in history[-8:]:
                    role_tag = "user" if msg["role"] == "user" else "model"
                    formatted_contents.append({"role": role_tag, "parts": [{"text": msg["content"]}]})
                
                # Append current prompt
                formatted_contents.append({"role": "user", "parts": [{"text": prompt}]})

                payload = {
                    "contents": formatted_contents,
                    "systemInstruction": {"parts": [{"text": CognitiveBrain.ASSISTANT_SYSTEM_PROMPT}]},
                    "generationConfig": {"temperature": 0.7, "maxOutputTokens": 2048}
                }

                req = urllib.request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    text_reply = data["candidates"][0]["content"]["parts"][0]["text"]
                    return text_reply, False, "gemini_online"
            except Exception as e:
                print(f"[Nova Brain] Cloud API fallback due to: {e}")

        # 3. Smart local cognitive reasoning fallback (works without API key)
        return CognitiveBrain.offline_assistant_response(prompt), True, "offline_brain"

    @staticmethod
    def handle_local_intent(prompt: str):
        p_lower = prompt.lower().strip()

        # Check for adding a task
        if p_lower.startswith("add task:") or p_lower.startswith("task:") or "టాస్క్ యాడ్" in p_lower:
            task_desc = prompt.split(":", 1)[-1].strip() if ":" in prompt else prompt.replace("టాస్క్ యాడ్", "").strip()
            if task_desc:
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                with db_manager.get_conn() as conn:
                    conn.execute("INSERT INTO assistant_tasks (task_text, priority, is_completed, created_at) VALUES (?, 'High', 0, ?)", (task_desc, now_str))
                    conn.commit()
                return f"✅ **Task Added Successfully!**\n\nI have saved your task to the planner: *\"{task_desc}\"*"

        # Check for adding a note
        if p_lower.startswith("note:") or p_lower.startswith("remember:") or "నోట్ రాసుకో" in p_lower:
            note_content = prompt.split(":", 1)[-1].strip() if ":" in prompt else prompt.replace("నోట్ రాసుకో", "").strip()
            if note_content:
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                title = note_content[:25] + ("..." if len(note_content) > 25 else "")
                with db_manager.get_conn() as conn:
                    conn.execute("INSERT INTO assistant_notes (title, body, created_at) VALUES (?, ?, ?)", (title, note_content, now_str))
                    conn.commit()
                return f"📝 **Note Saved in Memory!**\n\nI have logged your note: *\"{note_content}\"*"

        # Check for time & date query
        if any(w in p_lower for w in ["what time", "current time", "date today", "సమయం ఎంత", "ఈరోజు తేదీ"]):
            now = datetime.now()
            return f"🕒 **Current Time & Date**:\n- **Time**: {now.strftime('%I:%M %p')}\n- **Date**: {now.strftime('%A, %d %B %Y')}"

        return None

    @staticmethod
    def offline_assistant_response(prompt: str) -> str:
        p = prompt.lower()
        
        # Telugu conversational greetings
        if any(w in p for w in ["నమస్కారం", "హలో", "ఎలా ఉన్నావు", "బాగున్నావా"]):
            return (
                "**నమస్కారం!** 🙏 నేను మీ పర్సనల్ ఏఐ అసిస్టెంట్ **Nova AI**.\n\n"
                "నేను మీ టాస్క్‌లు, షెడ్యూల్స్, నోట్స్, మరియు ప్రశ్నల పరిష్కారంలో సహాయం చేయగలను. "
                "మీరు 'Add task: ...' లేదా 'Note: ...' అని టైప్ చేసి మీ రోజువారీ పనులను కూడా ప్లాన్ చేసుకోవచ్చు!"
            )
        
        # English greetings
        if any(w in p for w in ["hello", "hi nova", "hey", "who are you"]):
            return (
                "### 👋 Hello! I am Nova, your AI Personal Assistant.\n\n"
                "I can assist you with:\n"
                "- 📋 **Task Management**: Type `Task: Complete presentation` to schedule work.\n"
                "- 📝 **Quick Notes**: Type `Note: Buy groceries at 6 PM` to save memories.\n"
                "- 🎙️ **Voice Commands**: Click the microphone to speak to me directly.\n"
                "- 💡 **Intelligence**: Add your Google Gemini API Key in **Settings (⚙️)** for unlimited live generative reasoning."
            )
            
        # Code & Architecture query
        if any(w in p for w in ["python", "code", "function", "javascript", "sql"]):
            return (
                "### 💻 Nova Code Architecture\n\n"
                "Here is an efficient and clean solution pattern:\n\n"
                "```python\n"
                "import time\n\n"
                "def execute_assistant_routine(action: str) -> dict:\n"
                "    \"\"\"Simulates automated background personal assistant workflows.\"\"\"\n"
                "    return {'status': 'success', 'routine': action, 'timestamp': time.time()}\n"
                "```\n\n"
                "- 💡 *Tip*: You can connect your live Gemini API key in Settings (⚙️) anytime to generate full applications."
            )

        return (
            f"### 🤖 Nova AI Assistant\n\n"
            f"I have processed your request: **\"{prompt}\"**\n\n"
            f"- 📌 **Status**: Local Assistant Brain is active.\n"
            f"- 🚀 **Pro-Tip**: You can add your personal Gemini API key in the top **Settings ⚙️** icon for real-time generative capabilities."
        )

@app.route("/api/chat", methods=["POST"])
def chat_route():
    data = request.json or {}
    user_prompt = data.get("prompt", "").strip()
    api_key = data.get("api_key", "").strip()
    
    if not user_prompt:
        return jsonify({"success": False, "error": "Prompt cannot be empty"}), 400

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with db_manager.get_conn() as conn:
        conn.execute("INSERT INTO conversation_logs (role, content, timestamp) VALUES ('user', ?, ?)", (user_prompt, now_str))
        cur = conn.cursor()
        cur.execute("SELECT role, content FROM conversation_logs ORDER BY id DESC LIMIT 10")
        history = [dict(r) for r in reversed(cur.fetchall())]
        conn.commit()

    reply_text, is_offline, intent_mode = CognitiveBrain.query_assistant(user_prompt, history, api_key)
    ai_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with db_manager.get_conn() as conn:
        conn.execute("INSERT INTO conversation_logs (role, content, intent, timestamp) VALUES ('assistant', ?, ?, ?)", (reply_text, intent_mode, ai_time))
        conn.commit()

    return jsonify({
        "success": True,
        "reply": reply_text,
        "timestamp": ai_time,
        "is_offline": is_offline,
        "intent": intent_mode
    })

@app.route("/api/messages", methods=["GET"])
def get_messages():
    with db_manager.get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, role, content, intent, timestamp FROM conversation_logs ORDER BY id ASC")
        rows = [dict(r) for r in cur.fetchall()]
    return jsonify({"success": True, "messages": rows})

@app.route("/api/messages/clear", methods=["POST"])
def clear_messages():
    with db_manager.get_conn() as conn:
        conn.execute("DELETE FROM conversation_logs")
        conn.commit()
    return jsonify({"success": True, "message": "Conversation cleared."})

@app.route("/api/tasks", methods=["GET", "POST"])
def handle_tasks():
    if request.method == "POST":
        data = request.json or {}
        text = data.get("task_text", "").strip()
        priority = data.get("priority", "Medium")
        if not text:
            return jsonify({"success": False, "error": "Empty task description"}), 400
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        with db_manager.get_conn() as conn:
            conn.execute("INSERT INTO assistant_tasks (task_text, priority, is_completed, created_at) VALUES (?, ?, 0, ?)", (text, priority, now_str))
            conn.commit()
        return jsonify({"success": True, "message": "Task added"})

    with db_manager.get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM assistant_tasks ORDER BY is_completed ASC, id DESC")
        tasks = [dict(r) for r in cur.fetchall()]
    return jsonify({"success": True, "tasks": tasks})

@app.route("/api/tasks/<int:task_id>/toggle", methods=["POST"])
def toggle_task(task_id):
    with db_manager.get_conn() as conn:
        conn.execute("UPDATE assistant_tasks SET is_completed = 1 - is_completed WHERE id = ?", (task_id,))
        conn.commit()
    return jsonify({"success": True})

@app.route("/api/tasks/<int:task_id>", methods=["DELETE"])
def delete_task(task_id):
    with db_manager.get_conn() as conn:
        conn.execute("DELETE FROM assistant_tasks WHERE id = ?", (task_id,))
        conn.commit()
    return jsonify({"success": True})

@app.route("/api/notes", methods=["GET", "POST"])
def handle_notes():
    if request.method == "POST":
        data = request.json or {}
        title = data.get("title", "").strip() or "Quick Note"
        body = data.get("body", "").strip()
        if not body:
            return jsonify({"success": False, "error": "Empty note body"}), 400
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        with db_manager.get_conn() as conn:
            conn.execute("INSERT INTO assistant_notes (title, body, created_at) VALUES (?, ?, ?)", (title, body, now_str))
            conn.commit()
        return jsonify({"success": True, "message": "Note saved"})

    with db_manager.get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM assistant_notes ORDER BY id DESC")
        notes = [dict(r) for r in cur.fetchall()]
    return jsonify({"success": True, "notes": notes})

@app.route("/api/notes/<int:note_id>", methods=["DELETE"])
def delete_note(note_id):
    with db_manager.get_conn() as conn:
        conn.execute("DELETE FROM assistant_notes WHERE id = ?", (note_id,))
        conn.commit()
    return jsonify({"success": True})

PAGE_HTML = """
<!DOCTYPE html>
<html lang="en" class="h-full">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Nova AI - Cybernetic Personal Assistant</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.2.6/purify.min.js"></script>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css"/>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css"/>
  <style>
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
    .glass-panel {
      background: rgba(15, 23, 42, 0.75);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(51, 65, 85, 0.4);
    }
    .neon-border {
      box-shadow: 0 0 15px rgba(56, 189, 248, 0.25);
    }
    @keyframes pulseGlow {
      0%, 100% { transform: scale(1); opacity: 0.8; }
      50% { transform: scale(1.06); opacity: 1; filter: drop-shadow(0 0 12px #38bdf8); }
    }
    .pulse-ai { animation: pulseGlow 3s infinite ease-in-out; }
  </style>
</head>
<body class="h-full bg-slate-950 text-slate-100 flex flex-col font-sans overflow-hidden">
  
  <!-- Header Bar -->
  <header class="h-16 border-b border-slate-800 bg-slate-900/80 px-6 flex items-center justify-between z-20">
    <div class="flex items-center gap-3">
      <div class="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-500 to-indigo-600 flex items-center justify-center text-white shadow-lg pulse-ai">
        <i class="fa-solid fa-atom text-xl"></i>
      </div>
      <div>
        <h1 class="text-base font-bold tracking-wide flex items-center gap-2">
          Nova AI <span class="text-[10px] px-2 py-0.5 rounded-full bg-cyan-950 border border-cyan-500/30 text-cyan-400 font-mono">v3.2 Autonomous</span>
        </h1>
        <p class="text-xs text-slate-400">Intelligent Personal Assistant & Productivity Copilot</p>
      </div>
    </div>

    <!-- Quick Stats & Actions -->
    <div class="flex items-center gap-3">
      <div id="liveClock" class="text-xs font-mono text-cyan-300 hidden sm:block bg-slate-800 px-3 py-1.5 rounded-lg border border-slate-700">--:--:--</div>
      <button onclick="toggleVoiceSpeech()" id="voiceToggleBtn" title="Toggle Auto Read-Aloud" class="px-3 py-1.5 rounded-lg bg-slate-800 text-xs border border-slate-700 hover:bg-slate-700 flex items-center gap-1.5 text-slate-300">
        <i class="fa-solid fa-volume-high text-cyan-400" id="voiceIcon"></i> <span id="voiceStatusText">Voice: ON</span>
      </button>
      <button onclick="openSettingsModal()" title="Gemini Settings" class="p-2 rounded-lg bg-slate-800 text-slate-300 border border-slate-700 hover:bg-slate-700">
        <i class="fa-solid fa-gear"></i>
      </button>
      <button onclick="clearChatHistory()" title="Clear Chat" class="p-2 rounded-lg bg-rose-900/30 text-rose-300 border border-rose-800/40 hover:bg-rose-900/50">
        <i class="fa-solid fa-trash-can"></i>
      </button>
    </div>
  </header>

  <!-- Main Layout -->
  <div class="flex-1 flex overflow-hidden">
    
    <!-- Chat Stream (Center) -->
    <main class="flex-1 flex flex-col bg-slate-950 overflow-hidden relative">
      <!-- Background Ambient Glow -->
      <div class="absolute top-1/4 left-1/3 w-96 h-96 bg-cyan-600/10 rounded-full blur-3xl pointer-events-none"></div>
      <div class="absolute bottom-1/4 right-1/4 w-96 h-96 bg-indigo-600/10 rounded-full blur-3xl pointer-events-none"></div>

      <!-- Messages Window -->
      <div id="chatMessages" class="flex-1 overflow-y-auto p-6 space-y-4 z-10">
        <div id="welcomeCard" class="max-w-xl mx-auto text-center py-12 px-6 glass-panel rounded-2xl neon-border">
          <div class="w-16 h-16 mx-auto mb-3 rounded-full bg-gradient-to-tr from-cyan-500 to-indigo-600 flex items-center justify-center text-3xl shadow-lg pulse-ai">
            🤖
          </div>
          <h2 class="text-lg font-bold text-white mb-1">Greetings! I am Nova AI</h2>
          <p class="text-xs text-slate-400 mb-4">Your autonomous companion for task coordination, programming, quick notes, and inquiries.</p>
          <div class="grid grid-cols-2 gap-2 text-left text-xs">
            <div onclick="injectPrompt('Add task: Prepare project submission report')" class="p-2.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 cursor-pointer border border-slate-700/60">
              <span class="text-cyan-400 font-semibold block mb-0.5">📋 Schedule a Task</span>
              <span class="text-slate-400 text-[11px]">"Add task: Prepare project report"</span>
            </div>
            <div onclick="injectPrompt('Note: Meeting scheduled on Tuesday at 3 PM')" class="p-2.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 cursor-pointer border border-slate-700/60">
              <span class="text-emerald-400 font-semibold block mb-0.5">📝 Take a Note</span>
              <span class="text-slate-400 text-[11px]">"Note: Meeting at 3 PM"</span>
            </div>
            <div onclick="injectPrompt('నమస్కారం నోవా! ఈరోజు నా పనులను ప్లాన్ చేయి')" class="p-2.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 cursor-pointer border border-slate-700/60">
              <span class="text-amber-400 font-semibold block mb-0.5">🇮🇳 మాట్లాడండి</span>
              <span class="text-slate-400 text-[11px]">"నమస్కారం! ఈరోజు నా పనులు చెప్పు"</span>
            </div>
            <div onclick="injectPrompt('What time is it and how is my day structured?')" class="p-2.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 cursor-pointer border border-slate-700/60">
              <span class="text-indigo-400 font-semibold block mb-0.5">🕒 Assistant Brief</span>
              <span class="text-slate-400 text-[11px]">"What time is it & day status?"</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Input Dock -->
      <div class="p-4 border-t border-slate-800/80 bg-slate-900/60 backdrop-blur-md z-10">
        <form id="chatForm" onsubmit="handleFormSubmit(event)" class="max-w-4xl mx-auto flex items-end gap-2 bg-slate-900 border border-slate-700 rounded-2xl p-2 focus-within:border-cyan-500 transition-colors">
          <button type="button" id="micBtn" onclick="toggleVoiceRecording()" title="Speak to Nova" class="p-3 rounded-xl bg-slate-800 text-slate-400 hover:text-cyan-400 hover:bg-slate-700 transition">
            <i class="fa-solid fa-microphone text-sm" id="micIcon"></i>
          </button>
          <textarea id="promptInput" rows="1" placeholder="Instruct Nova AI... (Press Enter to Send)" class="flex-1 bg-transparent border-0 outline-none text-sm text-slate-100 px-2 py-2 resize-none max-h-32"></textarea>
          <button type="submit" id="sendBtn" class="px-5 py-2.5 bg-gradient-to-r from-cyan-500 to-indigo-600 hover:from-cyan-400 hover:to-indigo-500 text-white text-xs font-semibold rounded-xl flex items-center gap-1.5 shadow-md shadow-cyan-500/20">
            <span>Send</span> <i class="fa-solid fa-paper-plane text-[11px]"></i>
          </button>
        </form>
      </div>
    </main>

    <!-- Productivity Sidebar (Tasks & Notes) -->
    <aside class="w-80 border-l border-slate-800 bg-slate-900/90 hidden lg:flex flex-col z-20">
      
      <!-- Tab Headers -->
      <div class="flex border-b border-slate-800 text-xs font-semibold">
        <button id="tabBtnTasks" onclick="switchSidebarTab('tasks')" class="flex-1 py-3 text-center border-b-2 border-cyan-500 text-cyan-400">
          <i class="fa-solid fa-list-check mr-1.5"></i> Planner
        </button>
        <button id="tabBtnNotes" onclick="switchSidebarTab('notes')" class="flex-1 py-3 text-center border-b-2 border-transparent text-slate-400 hover:text-slate-200">
          <i class="fa-solid fa-note-sticky mr-1.5"></i> Notes
        </button>
      </div>

      <!-- Tasks Tab Panel -->
      <div id="tabPanelTasks" class="flex-1 flex flex-col p-4 overflow-hidden">
        <div class="flex items-center justify-between mb-3">
          <span class="text-xs font-bold uppercase tracking-wider text-slate-400">To-Do Tasks</span>
          <button onclick="promptAddTask()" class="text-xs bg-cyan-600/20 text-cyan-400 border border-cyan-500/30 px-2 py-1 rounded hover:bg-cyan-600/40">
            + New Task
          </button>
        </div>
        <div id="taskList" class="flex-1 overflow-y-auto space-y-2 pr-1"></div>
      </div>

      <!-- Notes Tab Panel -->
      <div id="tabPanelNotes" class="flex-1 hidden flex-col p-4 overflow-hidden">
        <div class="flex items-center justify-between mb-3">
          <span class="text-xs font-bold uppercase tracking-wider text-slate-400">Saved Notes</span>
          <button onclick="promptAddNote()" class="text-xs bg-emerald-600/20 text-emerald-400 border border-emerald-500/30 px-2 py-1 rounded hover:bg-emerald-600/40">
            + Add Note
          </button>
        </div>
        <div id="notesList" class="flex-1 overflow-y-auto space-y-2 pr-1"></div>
      </div>

    </aside>

  </div>

  <!-- Settings Dialog Modal -->
  <div id="settingsModal" class="fixed inset-0 bg-black/60 z-50 hidden flex items-center justify-center p-4">
    <div class="bg-slate-900 border border-slate-700 rounded-2xl max-w-md w-full p-6 space-y-4 shadow-2xl">
      <div class="flex justify-between items-center border-b border-slate-800 pb-3">
        <h3 class="font-bold text-sm text-white flex items-center gap-2">
          <i class="fa-solid fa-sliders text-cyan-400"></i> Assistant Intelligence Settings
        </h3>
        <button onclick="closeSettingsModal()" class="text-slate-400 hover:text-white"><i class="fa-solid fa-xmark"></i></button>
      </div>
      <div class="space-y-3 text-xs">
        <div>
          <label class="block text-slate-300 font-semibold mb-1">Google Gemini API Key (Optional):</label>
          <input type="password" id="apiKeyInput" placeholder="Enter AI Studio API Key..." class="w-full bg-slate-800 border border-slate-700 rounded-lg p-2.5 text-slate-100 outline-none focus:border-cyan-500"/>
          <p class="text-[10px] text-slate-500 mt-1">Leave empty to use the built-in Cognitive Offline Assistant Brain.</p>
        </div>
        <div>
          <label class="block text-slate-300 font-semibold mb-1">Speech Voice Language:</label>
          <select id="voiceLangSelect" class="w-full bg-slate-800 border border-slate-700 rounded-lg p-2.5 text-slate-100 outline-none">
            <option value="en-US">English (US)</option>
            <option value="en-IN">English (India)</option>
            <option value="te-IN">Telugu (తెలుగు)</option>
          </select>
        </div>
      </div>
      <div class="flex justify-end gap-2 pt-2 border-t border-slate-800 text-xs">
        <button onclick="closeSettingsModal()" class="px-4 py-2 border border-slate-700 rounded-lg text-slate-300 hover:bg-slate-800">Cancel</button>
        <button onclick="saveSettings()" class="px-4 py-2 bg-cyan-600 hover:bg-cyan-500 text-white rounded-lg font-semibold">Save Settings</button>
      </div>
    </div>
  </div>

  <script>
    let speechEnabled = true;
    let recognition = null;
    let isRecording = false;

    // Configure Marked & Highlight.js
    marked.setOptions({
      highlight: (code, lang) => hljs.highlightAuto(code).value,
      breaks: true
    });

    window.onload = () => {
      // Clock
      setInterval(() => {
        const now = new Date();
        document.getElementById("liveClock").textContent = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      }, 1000);

      // Restore settings
      document.getElementById("apiKeyInput").value = localStorage.getItem("nova_api_key") || "";
      document.getElementById("voiceLangSelect").value = localStorage.getItem("nova_voice_lang") || "en-US";

      // Enter key handler
      const tx = document.getElementById("promptInput");
      tx.onkeydown = (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          document.getElementById("chatForm").requestSubmit();
        }
      };

      initSpeechRecognition();
      loadMessages();
      loadTasks();
      loadNotes();
    };

    function initSpeechRecognition() {
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SpeechRecognition) {
        recognition = new SpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = false;
        recognition.lang = localStorage.getItem("nova_voice_lang") || "en-US";

        recognition.onstart = () => {
          isRecording = true;
          document.getElementById("micIcon").className = "fa-solid fa-circle-dot text-rose-500 animate-ping";
        };

        recognition.onresult = (event) => {
          const transcript = event.results[0][0].transcript;
          document.getElementById("promptInput").value = transcript;
          document.getElementById("chatForm").requestSubmit();
        };

        recognition.onerror = () => stopRecording();
        recognition.onend = () => stopRecording();
      }
    }

    function toggleVoiceRecording() {
      if (!recognition) {
        alert("Speech Recognition not supported in this browser. Please use Chrome or Edge.");
        return;
      }
      if (isRecording) {
        recognition.stop();
      } else {
        recognition.lang = document.getElementById("voiceLangSelect").value || "en-US";
        recognition.start();
      }
    }

    function stopRecording() {
      isRecording = false;
      document.getElementById("micIcon").className = "fa-solid fa-microphone text-sm";
    }

    function toggleVoiceSpeech() {
      speechEnabled = !speechEnabled;
      document.getElementById("voiceStatusText").textContent = speechEnabled ? "Voice: ON" : "Voice: OFF";
      document.getElementById("voiceIcon").className = speechEnabled ? "fa-solid fa-volume-high text-cyan-400" : "fa-solid fa-volume-xmark text-slate-500";
    }

    function speakText(text) {
      if (!speechEnabled || !window.speechSynthesis) return;
      window.speechSynthesis.cancel();
      // Strip markdown symbols for clean speech
      const plain = text.replace(/[*#`_\\[\\]()]/g, ' ');
      const utterance = new SpeechSynthesisUtterance(plain);
      utterance.lang = document.getElementById("voiceLangSelect").value || "en-US";
      utterance.rate = 1.0;
      window.speechSynthesis.speak(utterance);
    }

    function openSettingsModal() { document.getElementById("settingsModal").classList.remove("hidden"); }
    function closeSettingsModal() { document.getElementById("settingsModal").classList.add("hidden"); }
    function saveSettings() {
      localStorage.setItem("nova_api_key", document.getElementById("apiKeyInput").value.trim());
      localStorage.setItem("nova_voice_lang", document.getElementById("voiceLangSelect").value);
      closeSettingsModal();
    }

    function injectPrompt(text) {
      document.getElementById("promptInput").value = text;
      document.getElementById("chatForm").requestSubmit();
    }

    async function loadMessages() {
      const res = await fetch("/api/messages");
      const data = await res.json();
      if (data.messages && data.messages.length > 0) {
        document.getElementById("welcomeCard")?.remove();
        const box = document.getElementById("chatMessages");
        box.innerHTML = "";
        data.messages.forEach(m => appendBubble(m.role, m.content, m.timestamp));
      }
    }

    async function handleFormSubmit(e) {
      e.preventDefault();
      const tx = document.getElementById("promptInput");
      const prompt = tx.value.trim();
      if (!prompt) return;
      tx.value = "";
      document.getElementById("welcomeCard")?.remove();

      const timeNow = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      appendBubble("user", prompt, timeNow);

      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: prompt,
          api_key: localStorage.getItem("nova_api_key") || ""
        })
      });

      const data = await res.json();
      if (data.success) {
        appendBubble("assistant", data.reply, data.timestamp);
        speakText(data.reply);
        loadTasks();
        loadNotes();
      }
    }

    function appendBubble(role, content, timestamp) {
      const box = document.getElementById("chatMessages");
      const isUser = role === "user";
      const wrapper = document.createElement("div");
      wrapper.className = `flex ${isUser ? "justify-end" : "justify-start"} animate-fade-in`;

      const bubble = document.createElement("div");
      bubble.className = `max-w-xl ${isUser ? "bg-gradient-to-r from-cyan-600 to-indigo-600 text-white rounded-2xl rounded-tr-none" : "bg-slate-900 border border-slate-800 text-slate-100 rounded-2xl rounded-tl-none"} p-4 text-xs shadow-lg`;

      const header = document.createElement("div");
      header.className = "flex items-center gap-2 mb-1.5 opacity-75 text-[10px]";
      const icon = document.createElement("i");
      icon.className = isUser ? "fa-solid fa-user text-cyan-200" : "fa-solid fa-robot text-cyan-400";
      const sender = document.createElement("span");
      sender.className = "font-semibold";
      sender.textContent = isUser ? "You" : "Nova Assistant";
      header.append(icon, sender);

      const message = document.createElement("div");
      message.className = "prose prose-invert max-w-none text-xs leading-relaxed";
      if (isUser) {
        // User input is always rendered as text, never interpreted as HTML.
        message.textContent = String(content ?? "");
      } else {
        // Markdown is useful for assistant replies, but its HTML must be sanitized.
        message.innerHTML = DOMPurify.sanitize(marked.parse(String(content ?? "")));
      }

      const time = document.createElement("div");
      time.className = "text-[9px] mt-2 opacity-50 text-right";
      time.textContent = String(timestamp ?? "");
      bubble.append(header, message, time);
      wrapper.appendChild(bubble);
      box.appendChild(wrapper);
      box.scrollTop = box.scrollHeight;
    }

    async function clearChatHistory() {
      await fetch("/api/messages/clear", { method: "POST" });
      document.getElementById("chatMessages").innerHTML = `
        <div id="welcomeCard" class="max-w-xl mx-auto text-center py-12 px-6 glass-panel rounded-2xl neon-border">
          <div class="w-16 h-16 mx-auto mb-3 rounded-full bg-gradient-to-tr from-cyan-500 to-indigo-600 flex items-center justify-center text-3xl shadow-lg pulse-ai">🤖</div>
          <h2 class="text-lg font-bold text-white mb-1">Conversation Reset</h2>
          <p class="text-xs text-slate-400">All conversation memory cleared. How can I assist you now?</p>
        </div>
      `;
    }

    function switchSidebarTab(tab) {
      const isTasks = tab === 'tasks';
      document.getElementById("tabPanelTasks").classList.toggle("hidden", !isTasks);
      document.getElementById("tabPanelTasks").classList.toggle("flex", isTasks);
      document.getElementById("tabPanelNotes").classList.toggle("hidden", isTasks);
      document.getElementById("tabPanelNotes").classList.toggle("flex", !isTasks);

      document.getElementById("tabBtnTasks").className = isTasks ? "flex-1 py-3 text-center border-b-2 border-cyan-500 text-cyan-400" : "flex-1 py-3 text-center border-b-2 border-transparent text-slate-400 hover:text-slate-200";
      document.getElementById("tabBtnNotes").className = !isTasks ? "flex-1 py-3 text-center border-b-2 border-cyan-500 text-cyan-400" : "flex-1 py-3 text-center border-b-2 border-transparent text-slate-400 hover:text-slate-200";
    }

    async function loadTasks() {
      const res = await fetch("/api/tasks");
      const data = await res.json();
      const list = document.getElementById("taskList");
      list.replaceChildren();
      if (!data.tasks || data.tasks.length === 0) {
        const empty = document.createElement("div");
        empty.className = "text-center py-8 text-slate-500 text-xs";
        empty.textContent = 'No active tasks. Type "Task: ..." to add one!';
        list.appendChild(empty);
        return;
      }
      data.tasks.forEach(t => {
        const item = document.createElement("div");
        item.className = `p-2.5 rounded-lg border ${t.is_completed ? "bg-slate-900/40 border-slate-800 line-through text-slate-500" : "bg-slate-800/70 border-slate-700 text-slate-200"} text-xs flex items-center justify-between gap-2`;

        const taskContent = document.createElement("div");
        taskContent.className = "flex items-center gap-2 truncate cursor-pointer flex-1";
        taskContent.addEventListener("click", () => toggleTaskStatus(t.id));
        const statusIcon = document.createElement("i");
        statusIcon.className = t.is_completed ? "fa-regular fa-circle-check text-cyan-500" : "fa-regular fa-circle text-slate-400";
        const taskText = document.createElement("span");
        taskText.className = "truncate";
        taskText.textContent = String(t.task_text ?? "");
        taskContent.append(statusIcon, taskText);

        const deleteButton = document.createElement("button");
        deleteButton.className = "text-slate-500 hover:text-rose-400 p-1";
        deleteButton.type = "button";
        deleteButton.setAttribute("aria-label", "Delete task");
        deleteButton.addEventListener("click", () => deleteTaskItem(t.id));
        const deleteIcon = document.createElement("i");
        deleteIcon.className = "fa-solid fa-xmark";
        deleteButton.appendChild(deleteIcon);

        item.append(taskContent, deleteButton);
        list.appendChild(item);
      });
    }

    async function promptAddTask() {
      const desc = prompt("Enter task to schedule:");
      if (!desc) return;
      await fetch("/api/tasks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task_text: desc })
      });
      loadTasks();
    }

    async function toggleTaskStatus(id) {
      await fetch(`/api/tasks/${id}/toggle`, { method: "POST" });
      loadTasks();
    }

    async function deleteTaskItem(id) {
      await fetch(`/api/tasks/${id}`, { method: "DELETE" });
      loadTasks();
    }

    async function loadNotes() {
      const res = await fetch("/api/notes");
      const data = await res.json();
      const list = document.getElementById("notesList");
      list.replaceChildren();
      if (!data.notes || data.notes.length === 0) {
        const empty = document.createElement("div");
        empty.className = "text-center py-8 text-slate-500 text-xs";
        empty.textContent = 'No saved memories. Type "Note: ..." to save one!';
        list.appendChild(empty);
        return;
      }
      data.notes.forEach(n => {
        const item = document.createElement("div");
        item.className = "p-3 rounded-lg bg-slate-800/80 border border-slate-700 text-xs space-y-1";

        const header = document.createElement("div");
        header.className = "flex justify-between items-center";
        const title = document.createElement("span");
        title.className = "font-bold text-cyan-400 truncate";
        title.textContent = String(n.title ?? "");

        const deleteButton = document.createElement("button");
        deleteButton.className = "text-slate-500 hover:text-rose-400";
        deleteButton.type = "button";
        deleteButton.setAttribute("aria-label", "Delete note");
        deleteButton.addEventListener("click", () => deleteNoteItem(n.id));
        const deleteIcon = document.createElement("i");
        deleteIcon.className = "fa-solid fa-trash text-[10px]";
        deleteButton.appendChild(deleteIcon);
        header.append(title, deleteButton);

        const body = document.createElement("p");
        body.className = "text-slate-300 text-[11px] whitespace-pre-wrap";
        body.textContent = String(n.body ?? "");
        const created = document.createElement("span");
        created.className = "text-[9px] text-slate-500 block text-right";
        created.textContent = String(n.created_at ?? "");

        item.append(header, body, created);
        list.appendChild(item);
      });
    }

    async function promptAddNote() {
      const body = prompt("Enter note / memory to save:");
      if (!body) return;
      await fetch("/api/notes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: body.substring(0, 20), body: body })
      });
      loadNotes();
    }

    async function deleteNoteItem(id) {
      await fetch(`/api/notes/${id}`, { method: "DELETE" });
      loadNotes();
    }
  </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def index():
    return render_template_string(PAGE_HTML)

def launch_browser():
    """Waits for server initialization then opens local web browser."""
    time.sleep(1.5)
    url = f"http://localhost:{PORT}"
    print(f"\n[Nova Assistant] Automatically opening browser at {url} ...")
    webbrowser.open(url)

if __name__ == "__main__":
    print("=" * 68)
    print(f"  🤖 Nova AI - Autonomous Personal Assistant Web Server")
    print(f"  🌐 Interface URL: http://localhost:{PORT}")
    print("=" * 68)

    # Launch browser automatically in background thread
    threading.Thread(target=launch_browser, daemon=True).start()

    # Run Flask server with debug=False to avoid reloader loops in IDLE
    app.run(host="0.0.0.0", port=PORT, debug=False)