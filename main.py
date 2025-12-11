import os
import re
import math
import json
import requests
import threading
import numpy as np # New dependency for vector math
import customtkinter as ctk
from tkinter import filedialog, messagebox
from typing import List, Dict, Any

# --- Configuration ---
# Use separate endpoints for summary (chat) and embedding (search)
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_EMBEDDING_URL = "https://api.openai.com/v1/embeddings"
EMBEDDING_MODEL = "text-embedding-3-small" # Efficient and high-quality embedding model

# List of common models the user can select for the SUMMARY
MODELS = [
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4-turbo",
    "gpt-3.5-turbo"
]

MAX_TOKENS = 1000
LINES_PER_CHUNK = 500
SUPPORTED_EXTENSIONS = ('.js', '.jsx', '.ts', '.tsx', '.py', '.java', '.cpp', '.c', '.h', '.css', '.html', '.json', '.md', '.txt')
MAX_CONTEXT_LENGTH = 3000

# --- Core Logic Functions (UPDATED) ---

def split_into_chunks(content: str, lines_per_chunk: int) -> List[str]:
    """Splits content into chunks based on lines_per_chunk."""
    lines = content.split('\n')
    chunks = []
    for i in range(0, len(lines), lines_per_chunk):
        chunks.append('\n'.join(lines[i:i + lines_per_chunk]))
    return chunks

def cosine_similarity(emb1: List[float], emb2: List[float]) -> float:
    """Calculates cosine similarity between two high-dimensional vectors (embeddings)."""
    # Convert lists to NumPy arrays for efficient calculation
    vec1 = np.array(emb1)
    vec2 = np.array(emb2)
    
    dot_product = np.dot(vec1, vec2)
    magnitude = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    
    if magnitude == 0:
        return 0.0
    return dot_product / magnitude

class AISearchEngine:
    """Implements the core logic for indexing and searching code using official OpenAI embeddings."""
    def __init__(self):
        self.indexed_files: List[Dict[str, Any]] = []

    def _call_openai_api(self, api_key: str, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Helper to handle the HTTP request to OpenAI API."""
        if not api_key:
            raise EnvironmentError("OpenAI API Key is missing.")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        
        response = requests.post(endpoint, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()

    def _generate_semantic_data(self, api_key: str, model: str, text: str) -> Dict[str, Any]:
        """Generates both the official embedding vector and the LLM-based summary."""
        
        # 1. Generate Embedding Vector (for search score)
        embedding_payload = {
            "model": EMBEDDING_MODEL,
            "input": text[:MAX_CONTEXT_LENGTH]
        }
        embedding_data = self._call_openai_api(api_key, OPENAI_EMBEDDING_URL, embedding_payload)
        try:
            vector = embedding_data['data'][0]['embedding']
        except (IndexError, KeyError):
            raise ValueError("OpenAI Embedding API response structure is unexpected.")
            
        # 2. Generate Summary (for display)
        summary_prompt = (
            "Generate a semantic summary of this code in 50 words or less. "
            "Focus on what it does, its purpose, and key functionality. "
            "Respond ONLY with the summary text:\n\n"
            f"{text[:MAX_CONTEXT_LENGTH]}"
        )
        chat_payload = {
            "model": model,
            "max_tokens": MAX_TOKENS,
            "messages": [
                {"role": "system", "content": "You are a professional code summarizer. Your only task is to provide a brief, technical summary of the code chunk provided by the user. Do not add any conversational text, prefixes, or suffixes."},
                {"role": "user", "content": summary_prompt}
            ],
            "temperature": 0.0
        }
        chat_data = self._call_openai_api(api_key, OPENAI_CHAT_URL, chat_payload)
        
        try:
            summary = chat_data['choices'][0]['message']['content'].strip()
        except (IndexError, KeyError):
            raise ValueError("OpenAI Chat API response structure is unexpected.")
            
        return {"summary": summary, "vector": vector}

    def index_files(self, api_key: str, model: str, directory_path: str, update_callback=None):
        """Indexes all supported files in a directory, storing semantic vectors and summaries."""
        if not os.path.isdir(directory_path):
            raise FileNotFoundError(f"Directory '{directory_path}' not found.")

        files_to_index = []
        for root, _, files in os.walk(directory_path):
            for file_name in files:
                if file_name.lower().endswith(SUPPORTED_EXTENSIONS):
                    file_path = os.path.join(root, file_name)
                    files_to_index.append(file_path)

        if not files_to_index:
            raise ValueError("No supported files found to index.")

        self.indexed_files = []
        indexed_count = 0

        for file_path in files_to_index:
            file_name = os.path.basename(file_path)
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            except Exception as e:
                if update_callback: update_callback(f"Error reading {file_name}: {e}", 'error')
                continue
                
            chunks = split_into_chunks(content, LINES_PER_CHUNK)
            if update_callback: update_callback(f"Processing {file_name} ({len(chunks)} chunks)...", 'info')

            for i, chunk in enumerate(chunks):
                try:
                    # Calls both the embedding API and the chat API
                    semantic_data = self._generate_semantic_data(api_key, model, chunk)
                    self.indexed_files.append({
                        "fileName": file_name,
                        "chunkIndex": i,
                        "totalChunks": len(chunks),
                        "content": chunk,
                        "summary": semantic_data["summary"],
                        "vector": semantic_data["vector"] # Now storing the vector
                    })
                    indexed_count += 1
                    if update_callback: update_callback(f"Indexed chunk {indexed_count}...", 'progress')
                except Exception as e:
                    if update_callback: update_callback(f"API Error on {file_name} chunk {i+1}: {e}", 'error')
                    pass
        
        return indexed_count

    def search_code(self, api_key: str, model: str, query: str, top_k: int = 5, score_threshold: float = 0.7) -> List[Dict[str, Any]]:
        """Searches indexed files based on a natural language query using vector similarity."""
        if not self.indexed_files:
            raise ValueError("No files are indexed. Please index files first.")
        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        # Generate embedding vector for the query
        embedding_payload = {
            "model": EMBEDDING_MODEL,
            "input": query
        }
        embedding_data = self._call_openai_api(api_key, OPENAI_EMBEDDING_URL, embedding_payload)
        query_vector = embedding_data['data'][0]['embedding']

        # Calculate semantic similarities
        scored_results = []
        for file_data in self.indexed_files:
            # Use the cosine_similarity function with the high-dimensional vectors
            score = cosine_similarity(query_vector, file_data["vector"])
            scored_results.append({
                **file_data,
                "score": score
            })

        # Sort, filter, and return top K results
        top_results = sorted(scored_results, key=lambda x: x['score'], reverse=True)
        
        # Note: The score_threshold is typically higher (e.g., 0.7) for semantic embeddings
        final_results = [
            r for r in top_results
            if r['score'] >= score_threshold
        ][:top_k]

        return final_results

# --- CustomTkinter GUI Application (REMAINS ALMOST IDENTICAL) ---
# The GUI handles the inputs, threading, and output display. Only the logic calls changed.

class CodeSearchGUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # --- Basic Setup ---
        self.title("AI Code Search Engine (OpenAI Embeddings)")
        self.geometry("900x750")
        ctk.set_appearance_mode("System")  # Options: "Light", "Dark", "System"
        ctk.set_default_color_theme("blue") 
        
        # Initialize Engine
        self.engine = AISearchEngine()
        
        # Tkinter variables
        self.api_key_var = ctk.StringVar(value=os.environ.get("OPENAI_API_KEY", ""))
        self.model_var = ctk.StringVar(value=MODELS[0]) 
        self.directory_var = ctk.StringVar(value="No directory selected")
        self.query_var = ctk.StringVar()
        self.status_var = ctk.StringVar(value="Ready.")

        # --- Main Layout ---
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1) 

        # --- Header ---
        header = ctk.CTkLabel(self, text="AI Codebase Search (Semantic)", font=ctk.CTkFont(size=24, weight="bold"))
        header.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="n")

        # --- Section 1: Configuration (Key and Model) ---
        config_frame = self.create_section("1. Configuration", 1, 0, columnspan=1)
        
        ctk.CTkLabel(config_frame, text="OpenAI API Key:").grid(row=0, column=0, padx=10, pady=5, sticky="w")
        self.api_key_entry = ctk.CTkEntry(config_frame, textvariable=self.api_key_var, show='*', width=300)
        self.api_key_entry.grid(row=0, column=1, padx=10, pady=5, sticky="ew")
        self.api_key_entry.bind('<KeyRelease>', lambda e: self.check_initial_state())

        ctk.CTkLabel(config_frame, text="Summary LLM:").grid(row=1, column=0, padx=10, pady=5, sticky="w")
        self.model_combobox = ctk.CTkComboBox(config_frame, variable=self.model_var, values=MODELS, state='readonly', width=300)
        self.model_combobox.grid(row=1, column=1, padx=10, pady=5, sticky="ew")
        self.model_combobox.bind('<<ComboboxSelected>>', lambda e: self.check_initial_state())
        
        ctk.CTkLabel(config_frame, text=f"Embedding Model: {EMBEDDING_MODEL}", font=ctk.CTkFont(size=10, slant="italic")).grid(row=2, column=0, columnspan=2, padx=10, pady=(0, 5), sticky="w")


        # --- Section 2: Directory & Indexing ---
        index_frame = self.create_section("2. Indexing and Files", 2, 0, columnspan=1)
        
        ctk.CTkLabel(index_frame, text="Code Directory:").grid(row=0, column=0, padx=10, pady=5, sticky="w")
        self.dir_label = ctk.CTkLabel(index_frame, textvariable=self.directory_var, fg_color=("gray80", "gray20"), corner_radius=5, wraplength=350)
        self.dir_label.grid(row=0, column=1, padx=10, pady=5, sticky="ew")
        
        self.browse_button = ctk.CTkButton(index_frame, text="Browse", command=self.browse_directory, width=100)
        self.browse_button.grid(row=0, column=2, padx=10, pady=5, sticky="e")

        button_frame = ctk.CTkFrame(index_frame, fg_color="transparent")
        button_frame.grid(row=1, column=0, columnspan=3, padx=10, pady=(10, 5), sticky="ew")
        button_frame.grid_columnconfigure((0, 1), weight=1)
        
        self.index_button = ctk.CTkButton(button_frame, text="Start Indexing", command=self.start_indexing, state="disabled", fg_color="green", hover_color="darkgreen")
        self.index_button.grid(row=0, column=0, padx=5, pady=5, sticky="ew")
        
        self.clear_button = ctk.CTkButton(button_frame, text="Clear Index", command=self.clear_index, state="disabled", fg_color="red", hover_color="darkred")
        self.clear_button.grid(row=0, column=1, padx=5, pady=5, sticky="ew")


        # --- Section 3: Search ---
        search_frame = self.create_section("3. Search Query", 3, 0, columnspan=1)
        
        self.query_entry = ctk.CTkEntry(search_frame, textvariable=self.query_var, placeholder_text="Enter your natural language query (e.g., function that handles user authentication)", width=500)
        self.query_entry.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        self.query_entry.bind('<Return>', lambda e: self.start_search())
        
        self.search_button = ctk.CTkButton(search_frame, text="Search", command=self.start_search, state="disabled")
        self.search_button.grid(row=0, column=1, padx=10, pady=10, sticky="e")
        search_frame.grid_columnconfigure(0, weight=1)

        # --- Section 4: Results and Status ---
        results_frame = self.create_section("4. Results", 4, 0, columnspan=1)
        results_frame.grid_rowconfigure(0, weight=1)
        results_frame.grid_columnconfigure(0, weight=1)
        
        self.results_text = ctk.CTkTextbox(results_frame, height=250, width=800, state="disabled", font=("Consolas", 10))
        self.results_text.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        # Status Bar (at the bottom)
        self.status_bar = ctk.CTkLabel(self, textvariable=self.status_var, bg_color="gray30", corner_radius=0, anchor="w", padx=10)
        self.status_bar.grid(row=5, column=0, sticky="ew")
        
        self.check_initial_state()

    # --- GUI Helper Methods (Use threading.Thread and self.after as before) ---
    def create_section(self, title, row, column, columnspan=1):
        """Helper to create themed frames for sections."""
        section_frame = ctk.CTkFrame(self, border_width=1, corner_radius=8)
        section_frame.grid(row=row, column=column, columnspan=columnspan, padx=20, pady=10, sticky="ew")
        
        ctk.CTkLabel(section_frame, text=title, font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, padx=10, pady=(10, 5), sticky="w", columnspan=3)
        section_frame.grid_columnconfigure(1, weight=1)
        return section_frame

    def check_initial_state(self):
        dir_selected = self.directory_var.get() != "No directory selected"
        api_key_present = bool(self.api_key_var.get())
        files_indexed = len(self.engine.indexed_files) > 0

        can_index = dir_selected and api_key_present
        self.index_button.configure(state="normal" if can_index else "disabled")
        self.search_button.configure(state="normal" if files_indexed else "disabled")
        self.clear_button.configure(state="normal" if files_indexed else "disabled")
        
        if files_indexed:
            self.status_var.set(f"Ready. {len(self.engine.indexed_files)} chunks indexed.")
        elif dir_selected and api_key_present:
            self.status_var.set("Configuration complete. Ready to Index.")
        else:
             self.status_var.set("Please complete Configuration (API key & Directory selection).")

    def browse_directory(self):
        folder_path = filedialog.askdirectory(title="Select Codebase Directory")
        if folder_path:
            self.directory_var.set(folder_path)
            self.check_initial_state()
            
    def clear_index(self):
        self.engine.indexed_files = []
        self.update_results("Index cleared.\n", clear=True)
        self.check_initial_state()

    def update_results(self, message, message_type='info', clear=False):
        self.results_text.configure(state="normal")
        if clear:
            self.results_text.delete('1.0', "end")
        
        color = "#FFFFFF" 
        if message_type == 'error':
            color = "#FF9999"
        elif message_type == 'success':
            color = "#99FF99"
        elif message_type == 'header':
            color = "#88C0D0" 
        elif message_type == 'code':
            color = "#D4D4D4" 

        self.results_text.tag_config(message_type, foreground=color)
        self.results_text.insert("end", message, message_type)
        self.results_text.see("end")
        self.results_text.configure(state="disabled")

    def status_update_callback(self, message, message_type):
        self.after(0, lambda: self._handle_status_update(message, message_type))

    def _handle_status_update(self, message, message_type):
        self.status_var.set(message)
        if message_type == 'error':
            self.update_results(f"\n[ERROR] {message}\n", 'error')
        elif message_type == 'info':
            self.update_results(f"\n[INFO] {message}", 'info')

    # --- Multithreaded Operations (Updated calls to engine methods) ---
    
    def start_indexing(self):
        api_key = self.api_key_var.get()
        dir_path = self.directory_var.get()
        model = self.model_var.get()

        if not api_key or dir_path == "No directory selected" or not model:
            messagebox.showerror("Error", "Please complete all configuration steps.")
            return

        self.update_results("--- Starting Indexing Process ---\n", 'header', clear=True)
        self.index_button.configure(state="disabled")
        self.search_button.configure(state="disabled")
        self.clear_button.configure(state="disabled")
        self.status_var.set(f"Indexing with {model} and {EMBEDDING_MODEL} in progress... This may take a while.")

        threading.Thread(target=self._run_indexing_task, args=(api_key, model, dir_path), daemon=True).start()

    def _run_indexing_task(self, api_key, model, dir_path):
        try:
            indexed_count = self.engine.index_files(api_key, model, dir_path, self.status_update_callback)
            self.after(0, lambda: self.indexing_complete(indexed_count))
        except Exception as e:
            self.after(0, lambda: self.indexing_failed(e))

    def indexing_complete(self, indexed_count):
        if indexed_count > 0:
            file_names = set(f['fileName'] for f in self.engine.indexed_files)
            success_msg = f"Indexing Complete! Indexed {indexed_count} chunk(s) from {len(file_names)} file(s)."
            self.status_var.set(success_msg)
            self.update_results(f"\n{success_msg}\n", 'success')
        else:
            self.status_var.set("Indexing Finished. No chunks were successfully indexed.")
            self.update_results("\n[WARNING] No chunks were successfully indexed. Check for API/File errors.\n", 'error')
            
        self.check_initial_state()

    def indexing_failed(self, error):
        error_msg = f"Indexing Failed: {error}"
        self.status_var.set(error_msg)
        self.update_results(f"\n[FATAL ERROR] {error_msg}\n", 'error')
        self.check_initial_state()

    def start_search(self):
        query = self.query_var.get()
        api_key = self.api_key_var.get()
        model = self.model_var.get()

        if not query:
            messagebox.showerror("Error", "Please enter a search query.")
            return

        self.update_results(f"--- Searching for: '{query}' ---\n", 'header', clear=True)
        self.search_button.configure(state="disabled")
        self.status_var.set(f"Searching using {EMBEDDING_MODEL}...")

        threading.Thread(target=self._run_search_task, args=(api_key, model, query), daemon=True).start()

    def _run_search_task(self, api_key, model, query):
        try:
            # Note: The search_code function internally uses the embedding model
            results = self.engine.search_code(api_key, model, query)
            self.after(0, lambda: self.search_complete(results))
        except Exception as e:
            self.after(0, lambda: self.search_failed(e))

    def search_complete(self, results):
        self.status_var.set(f"Search complete. Found {len(results)} matches.")
        self.search_button.configure(state="normal")

        if not results:
            self.update_results("\nNo matching code found. Try a different query.\n", 'info')
            return

        for i, result in enumerate(results):
            score = (result['score'] * 100)
            
            self.update_results(f"\n--- Result {i+1} ({score:.2f}% match) ---\n", 'header')
            self.update_results(f"File: {result['fileName']} (Chunk {result['chunkIndex'] + 1}/{result['totalChunks']})\n", 'info')
            self.update_results(f"Summary: {result['summary']}\n", 'info')
            self.update_results("Code Snippet:\n", 'info')
            
            code_block = f"```\n{result['content']}\n```\n"
            self.update_results(code_block, 'code')


    def search_failed(self, error):
        error_msg = f"Search Failed: {error}"
        self.status_var.set(error_msg)
        self.update_results(f"\n[FATAL ERROR] {error_msg}\n", 'error')
        self.search_button.configure(state="normal")


# --- Main Application Execution ---

if __name__ == "__main__":
    app = CodeSearchGUI()
    app.mainloop()