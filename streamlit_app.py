"""Streamlit interface for the Document Intelligence RAG system.

Run with:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import html
import re
import time
from collections.abc import Callable, Iterable, Iterator

import streamlit as st

from app.config import DEMO_ALLOWED_FILENAMES, Settings, load_settings
from app.models import ChatTurn, IndexedDocument
from app.services.rag_pipeline import RagPipeline

st.set_page_config(
    page_title="Document Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXAMPLE_QUESTIONS = (
    "What are the key points in these documents?",
    "What are the main steps described in the document?",
    "Which pages mention the most important requirements?",
)

ALL_DOCUMENTS_SCOPE = "__all__"
CHAT_SCOPE_KEY = "chat_document_scope"
CHAT_SCOPE_HISTORY_KEY = "chat_scope_for_history"

# Only characters that create Markdown structure are escaped. Normal file
# names such as "handbook.pdf" stay readable.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]()#<>|!])")
_DOCUMENT_ICON = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M7 3.75h6.4L18 8.35v10.9a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4.75a1 1 0 0 1 1-1Z" '
    'stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/>'
    '<path d="M13 3.9v4.6h4.6M9.2 12.2h5.6M9.2 15.4h4.2" '
    'stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>'
    "</svg>"
)
_BRAND_HTML = """
<div class="di-brand">
  <div class="di-logo" aria-hidden="true">
    <svg width="21" height="21" viewBox="0 0 24 24" fill="none"
         xmlns="http://www.w3.org/2000/svg">
      <path d="M7 3.75h6.4L18 8.35v10.9a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4.75a1 1 0 0 1 1-1Z"
            stroke="white" stroke-width="1.6" stroke-linejoin="round"/>
      <path d="M13 3.9v4.6h4.6M9.2 12.2h5.6M9.2 15.4h4.2"
            stroke="white" stroke-width="1.6" stroke-linecap="round"/>
    </svg>
  </div>
  <div>
    <div class="di-brand-title">Document Intelligence</div>
    <div class="di-brand-sub">AI document workspace</div>
  </div>
</div>
<div class="di-section-label">Navigate</div>
<nav class="di-nav" aria-label="Workspace sections">
  <a class="di-nav-link" href="#dashboard-section">Workspace</a>
  <a class="di-nav-link" href="#upload-section">Upload PDFs</a>
  <a class="di-nav-link" href="#library-section">Document library</a>
  <a class="di-nav-link" href="#chat-section">AI assistant</a>
</nav>
"""

_DEMO_BRAND_HTML = _BRAND_HTML.replace(
    "AI document workspace", "Read-only public demo"
).replace(
    '  <a class="di-nav-link" href="#upload-section">Upload PDFs</a>\n', ""
)

APP_CSS = """
<style>
:root {
  --di-navy: #0b1f3a;
  --di-navy-soft: #102a4c;
  --di-blue: #2563eb;
  --di-blue-dark: #1d4ed8;
  --di-blue-soft: #eaf2ff;
  --di-bg: #f4f7fb;
  --di-surface: #ffffff;
  --di-border: #e2e8f0;
  --di-text: #0f172a;
  --di-muted: #64748b;
  color-scheme: light;
}
html, body, [class*="css"] {
  font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
}
.stApp {
  background: var(--di-bg);
  color: var(--di-text);
}
[data-testid="stHeader"] {
  background: rgba(244, 247, 251, 0.9);
}
.block-container {
  max-width: 1280px;
  padding-top: 1.4rem;
  padding-bottom: 3.5rem;
}
h1, h2, h3, h4 {
  letter-spacing: -0.02em;
}
/* Deep navy sidebar */
[data-testid="stSidebar"] {
  background: var(--di-navy);
  border-right: 1px solid #1c3354;
}
[data-testid="stSidebar"] > div:first-child {
  background: transparent;
  padding-top: 1rem;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  color: #c8d9f0;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  font-size: 0.74rem;
}
[data-testid="stSidebar"] hr {
  border-color: rgba(255, 255, 255, 0.12);
}
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"] {
  background: rgba(255, 255, 255, 0.07) !important;
  border: 1px solid rgba(255, 255, 255, 0.16) !important;
  border-radius: 10px !important;
}
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"] input {
  color: #f8fafc !important;
  font-size: 0.84rem;
}
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"] input::placeholder {
  color: #94a8c4 !important;
}
/* Hero uploader. This is the native st.file_uploader control, so its button
   opens the file picker directly. CSS only aligns it with the dashboard style. */
.st-key-hero_upload [data-testid="stFileUploader"] {
  width: 100%;
}
.st-key-hero_upload [data-testid="stFileUploaderDropzone"] {
  background: #f8fbff;
  border: 1px solid var(--di-border);
  border-radius: 12px;
  padding: 0.65rem;
  justify-content: center;
}
.st-key-hero_upload [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) {
  background: var(--di-blue);
  border: 1px solid var(--di-blue);
  border-radius: 10px;
  padding: 0.42rem 0.75rem;
  min-height: 2.35rem;
  align-items: center;
  gap: 0;
  box-shadow: 0 4px 10px rgba(37, 99, 235, 0.18);
  transition: background-color 150ms ease, border-color 150ms ease;
}
.st-key-hero_upload [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]):hover {
  background: var(--di-blue-dark);
  border-color: var(--di-blue-dark);
}
.st-key-hero_upload [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) > div {
  width: 100%;
  justify-content: center;
}
.st-key-hero_upload [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) button {
  width: 100%;
  justify-content: center;
  background: transparent;
  border: none;
  color: #ffffff;
  padding: 0;
  min-height: 0;
  box-shadow: none;
}
.st-key-hero_upload [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) button * {
  color: #ffffff;
}
.st-key-hero_upload [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) button p::after {
  content: " a PDF";
}
.st-key-hero_upload [data-testid="stFileUploaderDropzoneInstructions"] {
  display: none;
}
/* Buttons */
.stButton > button {
  border-radius: 10px;
  border: 1px solid #d7e0ec;
  font-weight: 600;
  min-height: 2.35rem;
  transition: background-color 150ms ease, border-color 150ms ease, box-shadow 150ms ease;
}
.stButton > button:hover {
  border-color: #9db9e8;
  background: #f8fbff;
}
.stButton > button:focus-visible {
  outline: 3px solid rgba(37, 99, 235, 0.35);
  outline-offset: 2px;
}
.stButton > button[kind="primary"] {
  background: var(--di-blue);
  border-color: var(--di-blue);
  color: #ffffff;
  box-shadow: 0 4px 10px rgba(37, 99, 235, 0.18);
}
.stButton > button[kind="primary"]:hover {
  background: var(--di-blue-dark);
  border-color: var(--di-blue-dark);
}
[data-testid="stSidebar"] .stButton > button {
  background: rgba(255, 255, 255, 0.075);
  color: #eaf2ff;
  border-color: rgba(255, 255, 255, 0.17);
}
[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(255, 255, 255, 0.13);
  border-color: rgba(255, 255, 255, 0.28);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: #3b82f6;
  border-color: #3b82f6;
  color: #ffffff;
  box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
  background: #2563eb;
  border-color: #2563eb;
}
/* Surfaces and conversation */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--di-surface);
  border: 1px solid var(--di-border);
  border-radius: 14px;
  padding: 0.85rem;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255, 255, 255, 0.045);
  border-color: rgba(255, 255, 255, 0.11);
  box-shadow: none;
  padding: 0.75rem;
}
[data-testid="stExpander"] {
  border: 1px solid var(--di-border);
  border-radius: 12px;
  background: var(--di-surface);
}
[data-testid="stSidebar"] [data-testid="stExpander"] {
  background: transparent;
  border-color: rgba(255, 255, 255, 0.14);
}
[data-testid="stChatMessage"] {
  background: var(--di-surface);
  border: 1px solid var(--di-border);
  border-radius: 16px;
  padding: 0.95rem 1.05rem;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  margin-bottom: 0.7rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: #eef4ff;
  border-color: #dbe7ff;
}
/* Keep assistant and markdown text readable on the light message card,
   even when the browser or Streamlit theme uses light text on dark backgrounds. */
main [data-testid="stMarkdownContainer"] {
  color: var(--di-text) !important;
  opacity: 1;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] div,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] span,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h4,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h5,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h6,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] b,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] em,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] i {
  color: var(--di-text) !important;
  opacity: 1;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] a {
  color: var(--di-blue-dark) !important;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] code {
  color: #0f172a !important;
  background: #eef2f7;
  border-radius: 4px;
  padding: 0.08rem 0.28rem;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] pre {
  background: #f1f5f9;
  border: 1px solid var(--di-border);
  border-radius: 8px;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] pre code {
  background: transparent;
  color: #0f172a !important;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] blockquote,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] blockquote p {
  color: #334155 !important;
  border-left-color: #cbd5e1;
}
[data-testid="stChatMessage"] [data-testid="stExpander"] summary,
[data-testid="stChatMessage"] [data-testid="stExpander"] summary p,
[data-testid="stChatMessage"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] li {
  color: var(--di-text) !important;
}
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] {
  color: #475569 !important;
}
[data-testid="stAlert"] {
  border-radius: 11px;
  font-size: 0.85rem;
}
/* Custom workspace components */
.di-brand {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  margin-bottom: 1.15rem;
}
.di-logo {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: var(--di-blue);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.di-brand-title {
  color: #ffffff;
  font-size: 0.98rem;
  font-weight: 700;
  line-height: 1.25;
}
.di-brand-sub {
  color: #9fb4d0;
  font-size: 0.69rem;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  margin-top: 0.2rem;
}
.di-section-label {
  color: #8098b8;
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin: 0.9rem 0 0.4rem;
}
.di-nav {
  display: grid;
  gap: 0.2rem;
  margin-bottom: 0.35rem;
}
.di-nav-link {
  display: block;
  padding: 0.48rem 0.62rem;
  border-radius: 9px;
  color: #cfe0f7 !important;
  font-size: 0.84rem;
  text-decoration: none !important;
  transition: background-color 150ms ease, color 150ms ease;
}
.di-nav-link:hover {
  background: rgba(255, 255, 255, 0.08);
  color: #ffffff !important;
}
.di-status-card {
  display: flex;
  align-items: flex-start;
  gap: 0.55rem;
  background: rgba(255, 255, 255, 0.055);
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 12px;
  padding: 0.62rem 0.7rem;
  margin: 0.35rem 0 0.55rem;
}
.di-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  margin-top: 0.35rem;
  flex-shrink: 0;
}
.di-dot-ready {
  background: #34d399;
  box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.16);
}
.di-dot-warn {
  background: #fbbf24;
  box-shadow: 0 0 0 3px rgba(251, 191, 36, 0.16);
}
.di-status-title {
  color: #ffffff;
  font-size: 0.78rem;
  font-weight: 600;
  line-height: 1.3;
}
.di-status-copy {
  color: #a9bdd8;
  font-size: 0.71rem;
  line-height: 1.4;
  overflow-wrap: anywhere;
}
.di-model-card {
  display: grid;
  gap: 0.3rem;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.09);
  border-radius: 12px;
  padding: 0.65rem 0.7rem;
  margin-bottom: 0.4rem;
}
.di-model-row {
  display: flex;
  justify-content: space-between;
  gap: 0.6rem;
  color: #a9bdd8;
  font-size: 0.7rem;
}
.di-model-row strong {
  color: #eaf2ff;
  font-weight: 500;
  text-align: right;
  overflow-wrap: anywhere;
}
.di-side-heading {
  color: #f1f5f9;
  font-size: 0.86rem;
  font-weight: 600;
  margin: 0.45rem 0 0.35rem;
}
.di-doc-card-head {
  display: flex;
  align-items: flex-start;
  gap: 0.6rem;
}
.di-doc-icon {
  width: 30px;
  height: 30px;
  border-radius: 9px;
  background: rgba(59, 130, 246, 0.2);
  color: #93c5fd;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.di-doc-name {
  color: #f1f5f9;
  font-size: 0.84rem;
  font-weight: 600;
  line-height: 1.35;
  overflow-wrap: anywhere;
}
.di-doc-meta {
  color: #a9bdd8;
  font-size: 0.7rem;
  margin-top: 0.15rem;
}
.di-page-anchor {
  scroll-margin-top: 1rem;
}
/* Main dashboard */
.di-hero {
  background: var(--di-surface);
  border: 1px solid var(--di-border);
  border-radius: 18px;
  padding: 1.45rem 1.6rem;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.035);
  position: relative;
  overflow: hidden;
}
.di-hero::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 4px;
  background: var(--di-blue);
}
.di-eyebrow {
  display: inline-flex;
  align-items: center;
  background: var(--di-blue-soft);
  color: var(--di-blue-dark);
  font-size: 0.67rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 0.28rem 0.55rem;
  border-radius: 999px;
  margin-bottom: 0.65rem;
}
.di-hero-title {
  color: var(--di-text);
  font-size: clamp(1.55rem, 2.5vw, 2.15rem);
  line-height: 1.15;
  font-weight: 750;
  margin: 0 0 0.45rem;
}
.di-hero-copy {
  color: #5b6b82;
  font-size: 0.93rem;
  line-height: 1.55;
  max-width: 62ch;
  margin: 0;
}
.di-hero-points {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-top: 0.85rem;
}
.di-hero-points span {
  color: #475569;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 999px;
  font-size: 0.7rem;
  padding: 0.25rem 0.55rem;
}
.di-section-head {
  margin: 1.35rem 0 0.6rem;
}
.di-section-head h2 {
  color: var(--di-text);
  font-size: 1.02rem;
  font-weight: 700;
  margin: 0 0 0.15rem;
}
.di-section-head p {
  color: var(--di-muted);
  font-size: 0.8rem;
  margin: 0;
  line-height: 1.45;
}
.di-stat-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
}
.di-stat-card {
  background: var(--di-surface);
  border: 1px solid var(--di-border);
  border-radius: 14px;
  padding: 0.85rem 0.95rem;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.di-stat-label {
  color: var(--di-muted);
  font-size: 0.73rem;
  font-weight: 600;
}
.di-stat-value {
  color: var(--di-text);
  font-size: 1.65rem;
  font-weight: 750;
  line-height: 1.2;
  margin-top: 0.2rem;
}
.di-stat-note {
  color: #8a99ad;
  font-size: 0.69rem;
  margin-top: 0.15rem;
}
.di-recent-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.9rem;
  background: var(--di-surface);
  border: 1px solid var(--di-border);
  border-radius: 12px;
  padding: 0.68rem 0.8rem;
}
.di-file-cell {
  min-width: 0;
}
.di-file-name {
  color: #14213d;
  font-size: 0.86rem;
  font-weight: 600;
  line-height: 1.35;
  overflow-wrap: anywhere;
}
.di-file-meta {
  color: var(--di-muted);
  font-size: 0.72rem;
  margin-top: 0.15rem;
}
.di-file-badge {
  color: #1d4ed8;
  background: var(--di-blue-soft);
  border-radius: 999px;
  font-size: 0.68rem;
  font-weight: 600;
  padding: 0.25rem 0.55rem;
  white-space: nowrap;
}
.di-empty {
  background: var(--di-surface);
  border: 1px dashed #cbd5e1;
  border-radius: 14px;
  padding: 1.25rem 1.15rem;
  text-align: center;
}
.di-empty-mark {
  width: 40px;
  height: 40px;
  margin: 0 auto 0.45rem;
  border-radius: 12px;
  background: var(--di-blue-soft);
  color: var(--di-blue);
  display: flex;
  align-items: center;
  justify-content: center;
}
.di-empty h3 {
  color: #14213d;
  font-size: 0.96rem;
  font-weight: 700;
  margin: 0 0 0.25rem;
}
.di-empty p {
  color: var(--di-muted);
  font-size: 0.82rem;
  line-height: 1.5;
  max-width: 58ch;
  margin: 0 auto;
}
/* Keep the workspace light even when the browser or OS uses a dark theme. */
html, body {
  background: var(--di-bg) !important;
  color: var(--di-text) !important;
}
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
  background-color: var(--di-bg) !important;
}
[data-testid="stBottom"] {
  border-top: 1px solid #e6edf6;
}
main [data-testid="stForm"] {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}
main [data-testid="stTextInputRootElement"] {
  background: #ffffff !important;
  border: 1px solid #d7e0ec !important;
  border-radius: 14px !important;
  min-height: 3rem;
}
main [data-testid="stTextInputRootElement"]:focus-within {
  border-color: var(--di-blue) !important;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
}
main [data-testid="stTextInputRootElement"] input {
  background: transparent !important;
  color: var(--di-text) !important;
  padding: 0.65rem 0.95rem !important;
  font-size: 0.94rem;
}
main [data-testid="stTextInputRootElement"] input::placeholder {
  color: #7c8da5 !important;
}
main [data-testid="stBaseButton-primaryFormSubmit"] {
  background-color: var(--di-blue) !important;
  border-color: var(--di-blue) !important;
  color: #ffffff !important;
  border-radius: 14px !important;
  min-height: 3rem;
  box-shadow: 0 4px 10px rgba(37, 99, 235, 0.18);
}
main [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background-color: var(--di-blue-dark) !important;
  border-color: var(--di-blue-dark) !important;
}
main [data-testid="stBaseButton-primaryFormSubmit"]:focus-visible {
  outline: 3px solid rgba(37, 99, 235, 0.35);
  outline-offset: 2px;
}
main [data-testid="stBaseButton-primaryFormSubmit"]:disabled {
  background-color: #e2e8f0 !important;
  border-color: #e2e8f0 !important;
  color: #94a3b8 !important;
  box-shadow: none;
}
.stButton > button[kind="secondary"] {
  background-color: #ffffff !important;
  color: #14213d !important;
  border-color: #d7e0ec !important;
}
.stButton > button[kind="secondary"]:hover {
  background-color: #f8fbff !important;
  border-color: #9db9e8 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
  background-color: rgba(255, 255, 255, 0.075) !important;
  color: #eaf2ff !important;
  border-color: rgba(255, 255, 255, 0.17) !important;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
  background-color: rgba(255, 255, 255, 0.13) !important;
  border-color: rgba(255, 255, 255, 0.28) !important;
}
[data-testid="stExpander"] summary {
  color: #14213d !important;
  background-color: var(--di-surface) !important;
}
[data-testid="stExpander"] summary:hover,
[data-testid="stExpander"] summary:focus-visible {
  background-color: #f1f5fb !important;
  color: #14213d !important;
}
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {
  color: #14213d !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {
  color: #cfe0f7 !important;
  background-color: transparent !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
  background-color: rgba(255, 255, 255, 0.08) !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
[data-testid="stSidebar"] [data-testid="stExpander"] summary span,
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
  color: #cfe0f7 !important;
}
@media (max-width: 900px) {
  .block-container {
    padding-left: 1rem;
    padding-right: 1rem;
  }
  .di-hero {
    padding: 1.15rem 1.2rem;
  }
  .di-stat-grid {
    grid-template-columns: 1fr;
  }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation: none !important;
    transition: none !important;
    scroll-behavior: auto !important;
  }
}
</style>
"""


def _safe(value: object) -> str:
    """Escape a value for use inside HTML."""
    return html.escape(str(value), quote=True)


def _escape_markdown(value: str) -> str:
    """Escape Markdown control characters in a dynamic label."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", value)


def _page_label(page_count: int) -> str:
    return f"{page_count} page" if page_count == 1 else f"{page_count} pages"


def _chunk_label(chunk_count: int) -> str:
    return f"{chunk_count} chunk" if chunk_count == 1 else f"{chunk_count} chunks"


def _streamlit_secrets() -> dict[str, str] | None:
    """Return Streamlit secrets as a plain dict, or None when no file exists."""
    try:
        return {str(key): str(value) for key, value in st.secrets.items()}
    except Exception:
        return None


@st.cache_resource(show_spinner="Preparing your workspace...")
def get_resources() -> tuple[Settings, RagPipeline]:
    """Load settings and build the pipeline once per server process."""
    settings = load_settings(secrets=_streamlit_secrets())
    return settings, RagPipeline.from_settings(settings)


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "history" not in st.session_state:
        st.session_state.history = []


def _demo_documents(documents: list[IndexedDocument]) -> list[IndexedDocument]:
    """Keep only approved demo documents, in allowlist order."""
    order = {
        filename: index
        for index, filename in enumerate(DEMO_ALLOWED_FILENAMES)
    }
    allowed = [document for document in documents if document.filename in order]
    return sorted(allowed, key=lambda document: order[document.filename])


def _fetch_documents(
    pipeline: RagPipeline, index_ready: bool
) -> tuple[list[IndexedDocument], str | None]:
    """Read the document list once per run, with a clear error state."""
    if not index_ready:
        return [], None
    try:
        return pipeline.list_documents(), None
    except Exception as exc:
        return [], str(exc)


def render_sources(sources: list[tuple[str, int]]) -> None:
    """Render source references with safe Markdown labels."""
    with st.expander(f"Sources ({len(sources)})"):
        for filename, page in sources:
            st.markdown(f"- **{_escape_markdown(str(filename))}**, page {page}")


def _render_connection_status(
    settings: Settings,
    index_ready: bool,
    index_problem: str | None,
    index_missing: bool,
) -> None:
    if index_ready:
        status_text = "Index ready"
        dot_class = "di-dot-ready"
    elif index_missing:
        status_text = "Index not created"
        dot_class = "di-dot-warn"
    else:
        status_text = "Connection needs attention"
        dot_class = "di-dot-warn"
    if index_problem and not index_ready and not index_missing:
        status_text = index_problem
    st.markdown(
        f"""
        <div class="di-status-card">
          <span class="di-dot {dot_class}" aria-hidden="true"></span>
          <div>
            <div class="di-status-title">Pinecone</div>
            <div class="di-status-copy">{_safe(settings.pinecone_index_name)} · {_safe(status_text)}</div>
          </div>
        </div>
        <div class="di-model-card">
          <div class="di-model-row"><span>Answer model</span><strong>{_safe(settings.chat_model)}</strong></div>
          <div class="di-model-row"><span>Embedding model</span><strong>{_safe(settings.embedding_model)}</strong></div>
          <div class="di-model-row"><span>Namespace</span><strong>{_safe(settings.pinecone_namespace)}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_document_card(
    document: IndexedDocument,
    pipeline: RagPipeline,
    *,
    allow_delete: bool = True,
) -> None:
    page_count = len(document.pages)
    pages = ", ".join(str(page) for page in document.pages[:6]) or "-"
    if len(document.pages) > 6:
        pages += " ..."
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="di-doc-card-head">
              <span class="di-doc-icon" aria-hidden="true">{_DOCUMENT_ICON}</span>
              <div>
                <div class="di-doc-name">{_safe(document.filename)}</div>
                <div class="di-doc-meta">{_page_label(page_count)} · {_chunk_label(document.chunk_count)}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Pages with text: {pages} · ID {document.doc_id[:12]}")
        if allow_delete and st.session_state.get("confirm_delete") == document.doc_id:
            st.warning(
                f"Delete '{document.filename}' and its {document.chunk_count} chunks?"
            )
            confirm_col, cancel_col = st.columns(2)
            if confirm_col.button(
                "Confirm delete",
                key=f"confirm_{document.doc_id}",
                type="primary",
                use_container_width=True,
            ):
                try:
                    removed = pipeline.delete_document(document.doc_id)
                except Exception as exc:
                    st.error(f"Could not delete '{document.filename}': {exc}")
                else:
                    st.session_state.pop("confirm_delete", None)
                    if st.session_state.get(CHAT_SCOPE_KEY) == document.doc_id:
                        st.session_state[CHAT_SCOPE_KEY] = ALL_DOCUMENTS_SCOPE
                    st.toast(f"Deleted '{document.filename}' ({removed} chunks).")
                    st.rerun()
            if cancel_col.button(
                "Cancel",
                key=f"cancel_{document.doc_id}",
                use_container_width=True,
            ):
                st.session_state.pop("confirm_delete", None)
                st.rerun()
        elif allow_delete and st.button(
            "Delete",
            key=f"delete_{document.doc_id}",
            icon=":material/delete:",
            use_container_width=True,
        ):
            st.session_state.confirm_delete = document.doc_id
            st.rerun()


def _render_upload_panel(
    settings: Settings,
    pipeline: RagPipeline,
    index_ready: bool,
) -> tuple[bool, list[IndexedDocument], str | None]:
    """Render the real uploader, index action, and progress in the hero."""
    if "uploader_version" not in st.session_state:
        st.session_state["uploader_version"] = 0
    uploader_key = f"pdf_uploader_{st.session_state['uploader_version']}"
    with st.container(key="hero_upload"):
        uploaded_files = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            accept_multiple_files=True,
            key=uploader_key,
            max_upload_size=settings.max_file_size_mb,
            help=(
                f"Text-based PDFs only. Maximum size: {settings.max_file_size_mb} MB per file. "
                "No OCR."
            ),
            label_visibility="collapsed",
        )
        st.caption(
            f"Text-based PDFs only · max {settings.max_file_size_mb} MB each · no OCR"
        )

        documents_changed = False
        documents: list[IndexedDocument] = []
        doc_error: str | None = None

        if uploaded_files:
            names = ", ".join(uploaded.name for uploaded in uploaded_files)
            st.caption(f"Upload selected: {names}")

        if uploaded_files and st.button(
            "Index uploaded files",
            type="primary",
            icon=":material/upload:",
            use_container_width=True,
            key="index_uploaded_files",
        ):
            if not index_ready:
                st.error("Create the Pinecone index first.")
            else:
                total = len(uploaded_files)
                progress = st.progress(
                    0.0,
                    text=f"Upload selected: {total} file(s) ready to index.",
                )
                successful = 0
                failed = 0
                last_overall = 0.0
                for position, uploaded in enumerate(uploaded_files, start=1):
                    data = uploaded.getvalue()
                    if len(data) > settings.max_file_size_bytes:
                        failed += 1
                        last_overall = min((position - 1) / total, 0.99)
                        progress.progress(
                            last_overall,
                            text=f"Failed: '{uploaded.name}' is too large.",
                        )
                        st.error(
                            f"'{uploaded.name}' is too large. The limit is "
                            f"{settings.max_file_size_mb} MB."
                        )
                        continue

                    file_fraction = 0.0

                    def on_progress(
                        stage: str,
                        fraction: float,
                        detail: str = "",
                        _position: int = position,
                        _uploaded: object = uploaded,
                    ) -> None:
                        nonlocal last_overall, file_fraction
                        file_fraction = max(0.0, min(float(fraction), 1.0))
                        last_overall = min(
                            ((_position - 1) + file_fraction) / total, 0.99
                        )
                        text = (
                            f"{stage}: '{getattr(_uploaded, 'name', 'file')}' "
                            f"({_position} of {total})"
                        )
                        if detail:
                            text += f" — {detail}"
                        progress.progress(last_overall, text=text)

                    with st.spinner(f"Indexing '{uploaded.name}'..."):
                        try:
                            result = pipeline.ingest_pdf(
                                data, uploaded.name, on_progress=on_progress
                            )
                        except Exception as exc:
                            failed += 1
                            last_overall = min(
                                ((position - 1) + file_fraction) / total, 0.99
                            )
                            progress.progress(
                                last_overall,
                                text=f"Failed: '{uploaded.name}' was not indexed.",
                            )
                            st.error(f"'{uploaded.name}': {exc}")
                        else:
                            successful += 1
                            documents_changed = True
                            last_overall = min(position / total, 0.99)
                            progress.progress(
                                last_overall,
                                text=f"Completed: '{uploaded.name}' indexed.",
                            )
                            action = (
                                "Replaced" if result.replaced_existing else "Indexed"
                            )
                            reused = (
                                f" Reused {result.reused_chunks} already-stored chunks."
                                if result.reused_chunks
                                else ""
                            )
                            st.success(
                                f"{action} '{result.filename}': {result.chunk_count} of "
                                f"{result.chunk_count} chunks indexed, 0 failed "
                                f"({result.page_count} pages).{reused}"
                            )

                if failed == 0:
                    progress.progress(
                        1.0,
                        text=(
                            f"Completed — {successful} of {total} file(s) indexed."
                        ),
                    )
                else:
                    if successful:
                        final_fraction = min(successful / total, 0.99)
                        state_text = (
                            f"Partially completed — {successful} of {total} "
                            f"file(s) indexed, {failed} failed."
                        )
                    else:
                        final_fraction = min(last_overall, 0.99)
                        state_text = f"Failed — 0 of {total} file(s) indexed."
                    progress.progress(final_fraction, text=state_text)

                if documents_changed:
                    documents, doc_error = _fetch_documents(pipeline, index_ready)

        if uploaded_files and st.button(
            "Remove selected files",
            key="remove_selected_files",
            use_container_width=True,
        ):
            st.session_state["uploader_version"] = (
                int(st.session_state.get("uploader_version", 0)) + 1
            )
            st.rerun()

        return documents_changed, documents, doc_error


def render_sidebar(
    settings: Settings,
    pipeline: RagPipeline,
    index_ready: bool,
    index_problem: str | None,
    index_missing: bool,
    documents: list[IndexedDocument],
    doc_error: str | None,
) -> None:
    """Render the navy workspace sidebar library."""
    with st.sidebar:
        st.markdown(
            _DEMO_BRAND_HTML if settings.is_demo else _BRAND_HTML,
            unsafe_allow_html=True,
        )

        _render_connection_status(settings, index_ready, index_problem, index_missing)

        if not index_ready:
            if settings.is_demo:
                st.error(
                    "The public demo is not ready yet. The demo owner needs to "
                    "prepare the demo data."
                )
            else:
                st.error(
                    "The Pinecone index does not exist yet. Create it to start indexing documents."
                    if index_missing
                    else f"The Pinecone index is not ready: {index_problem or 'connection error'}"
                )
                if st.button(
                    "Create Pinecone index",
                    type="primary",
                    use_container_width=True,
                    key="create_pinecone_index",
                ):
                    try:
                        pipeline.ensure_index(create=True)
                    except Exception as exc:
                        st.error(f"Could not create the index: {exc}")
                    else:
                        st.success("Index created.")
                        st.rerun()
        else:
            st.markdown(
                f'<div class="di-status-copy">Connected to <strong>{_safe(settings.pinecone_index_name)}</strong> in {_safe(settings.pinecone_region)}.</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        library_heading = "Demo documents" if settings.is_demo else "Document library"
        st.markdown(
            '<div id="library-section" class="di-page-anchor"></div>'
            '<div class="di-section-label">Library</div>'
            f'<div class="di-side-heading">{library_heading}</div>',
            unsafe_allow_html=True,
        )
        if doc_error:
            st.error(f"Could not list documents: {doc_error}")
        search = st.text_input(
            "Search documents",
            placeholder="Search by filename or ID",
            key="document_search",
        )
        query = (search or "").strip().lower()
        visible_docs = [
            document
            for document in documents
            if not query
            or query in document.filename.lower()
            or query in document.doc_id.lower()
        ]

        if not doc_error and index_ready and not documents:
            st.caption(
                "The public demo documents are not loaded yet."
                if settings.is_demo
                else "No documents indexed yet. Upload a PDF above to start."
            )
        elif not doc_error and documents and not visible_docs:
            st.caption("No documents match your search.")
        for document in visible_docs:
            _render_document_card(
                document, pipeline, allow_delete=not settings.is_demo
            )

        st.divider()
        if st.button(
            "Clear conversation",
            icon=":material/delete_sweep:",
            use_container_width=True,
            key="clear_conversation",
        ):
            st.session_state.messages = []
            st.session_state.history = []
            st.rerun()
        st.caption("Chat history stays in this browser session only.")


def _render_hero(
    settings: Settings,
    pipeline: RagPipeline,
    index_ready: bool,
) -> tuple[bool, list[IndexedDocument], str | None]:
    if settings.is_demo:
        st.markdown(
            """
            <div class="di-hero">
              <div class="di-eyebrow">Read-only portfolio demo</div>
              <h1 class="di-hero-title">Ask questions about the demo documents</h1>
              <p class="di-hero-copy">
                This public demo contains a fictional library handbook and
                approved study PDFs. Answers use retrieved excerpts and show
                page-level sources. Upload, deletion, and admin controls are
                turned off.
              </p>
              <div class="di-hero-points">
                <span>Read-only demo</span>
                <span>Approved PDFs</span>
                <span>Page-level sources</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return False, [], None

    hero_col, action_col = st.columns([3.4, 1], vertical_alignment="center")
    with hero_col:
        st.markdown(
            """
            <div class="di-hero">
              <div class="di-eyebrow">AI document workspace</div>
              <h1 class="di-hero-title">Welcome to your document workspace</h1>
              <p class="di-hero-copy">
                Upload PDFs, browse your library, and ask questions against
                retrieved excerpts. Answers include page-level source references
                so you can check the evidence.
              </p>
              <div class="di-hero-points">
                <span>PDF upload</span>
                <span>Streaming answers</span>
                <span>Page-level sources</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with action_col:
        st.markdown(
            '<div id="upload-section" class="di-page-anchor"></div>',
            unsafe_allow_html=True,
        )
        documents_changed, documents, doc_error = _render_upload_panel(
            settings, pipeline, index_ready
        )
    return documents_changed, documents, doc_error


def _render_stats(
    documents: list[IndexedDocument], doc_error: str | None
) -> None:
    doc_count = len(documents)
    chunk_count = sum(document.chunk_count for document in documents)
    page_count = sum(len(document.pages) for document in documents)
    if doc_error:
        docs_value = chunks_value = pages_value = "—"
    else:
        docs_value = str(doc_count)
        chunks_value = str(chunk_count)
        pages_value = str(page_count)
    st.markdown(
        '<div class="di-section-head"><h2>Workspace overview</h2>'
        "<p>Live counts from the documents in your Pinecone index.</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="di-stat-grid" aria-label="Document statistics">
          <div class="di-stat-card">
            <div class="di-stat-label">Indexed documents</div>
            <div class="di-stat-value">{docs_value}</div>
            <div class="di-stat-note">PDF files in your library</div>
          </div>
          <div class="di-stat-card">
            <div class="di-stat-label">Indexed chunks</div>
            <div class="di-stat-value">{chunks_value}</div>
            <div class="di-stat-note">Searchable text sections</div>
          </div>
          <div class="di-stat-card">
            <div class="di-stat-label">Pages with text</div>
            <div class="di-stat-value">{pages_value}</div>
            <div class="di-stat-note">Pages that contain extracted text</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_recent_documents(
    documents: list[IndexedDocument],
    doc_error: str | None,
    *,
    is_demo: bool = False,
) -> None:
    description = (
        "The authored sample document in this read-only public demo."
        if is_demo
        else "Documents currently in your library. Use the sidebar to search, manage, or delete files."
    )
    st.markdown(
        '<div class="di-section-head"><h2>Recent documents</h2>'
        f"<p>{description}</p></div>",
        unsafe_allow_html=True,
    )
    if doc_error:
        st.warning(
            "Document details are unavailable right now. "
            "The sidebar shows the connection error."
        )
        return
    if not documents:
        empty_title = "Demo documents not loaded yet" if is_demo else "No documents yet"
        empty_copy = (
            "The demo owner needs to run the demo preparation step before questions can be answered."
            if is_demo
            else "Upload a text-based PDF from the sidebar to build your document library."
        )
        st.markdown(
            f"""
            <div class="di-empty">
              <div class="di-empty-mark" aria-hidden="true">{_DOCUMENT_ICON}</div>
              <h3>{empty_title}</h3>
              <p>{empty_copy}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    recent = documents[:5]
    for document in recent:
        pages = len(document.pages)
        st.markdown(
            f"""
            <div class="di-recent-row">
              <div class="di-file-cell">
                <div class="di-file-name">{_safe(document.filename)}</div>
                <div class="di-file-meta">{_page_label(pages)} · {_chunk_label(document.chunk_count)} · ID {_safe(document.doc_id[:12])}</div>
              </div>
              <span class="di-file-badge">{_chunk_label(document.chunk_count)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if len(documents) > len(recent):
        st.caption(
            f"+ {len(documents) - len(recent)} more document(s) in the sidebar library."
        )


def _render_chat_empty_state(
    index_ready: bool,
    documents: list[IndexedDocument],
    *,
    is_demo: bool = False,
) -> None:
    if not index_ready:
        if is_demo:
            title = "Public demo is not ready"
            copy = "The demo owner needs to prepare the demo index before questions can be answered."
        else:
            title = "Connect your document library"
            copy = "Create the Pinecone index in the sidebar, then upload a PDF to start asking questions."
        st.markdown(
            f"""
            <div class="di-empty">
              <div class="di-empty-mark" aria-hidden="true">✦</div>
              <h3>{title}</h3>
              <p>{copy}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    if not documents:
        if is_demo:
            title = "Demo documents not loaded yet"
            copy = "The demo owner needs to prepare the sample document before questions can be answered."
        else:
            title = "Your library is ready for its first document"
            copy = "Upload a PDF from the sidebar. Then ask a question and I will answer from the retrieved excerpts."
        st.markdown(
            f"""
            <div class="di-empty">
              <div class="di-empty-mark" aria-hidden="true">✦</div>
              <h3>{title}</h3>
              <p>{copy}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        """
        <div class="di-empty">
          <div class="di-empty-mark" aria-hidden="true">✦</div>
          <h3>Ask your documents</h3>
          <p>Choose an example question or type your own below. Answers show the file names and pages used.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(3)
    for index, example in enumerate(EXAMPLE_QUESTIONS):
        with cols[index % 3]:
            if st.button(
                example,
                key=f"example_question_{index}",
                use_container_width=True,
            ):
                st.session_state["pending_question"] = example
                st.rerun()


_STREAM_PIECE_RE = re.compile(r"\S+\s*|\s+")
STREAM_PACING_SECONDS = 0.018
STREAM_MAX_PACING_SECONDS = 1.2


def _pace_answer_stream(
    stream: Iterable[str],
    *,
    delay: float = STREAM_PACING_SECONDS,
    max_delay: float = STREAM_MAX_PACING_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[str]:
    """Yield word-sized pieces with bounded pauses so text streams visibly.

    Gemini can send a short answer in one fast burst. Splitting each chunk
    and pausing briefly makes progress visible. The total added delay is
    capped so answers do not become slow.
    """
    remaining = max(0.0, max_delay)
    for chunk in stream:
        if not isinstance(chunk, str):
            yield chunk
            continue
        pieces = _STREAM_PIECE_RE.findall(chunk)
        for piece in pieces:
            yield piece
            if remaining > 0 and delay > 0:
                wait = min(delay, remaining)
                sleep(wait)
                remaining -= wait


def _render_chat(
    settings: Settings,
    pipeline: RagPipeline,
    index_ready: bool,
    documents: list[IndexedDocument],
) -> None:
    st.markdown(
        '<div id="chat-section" class="di-page-anchor"></div>'
        '<div class="di-section-head"><h2>AI assistant</h2>'
        "<p>Answers use retrieved excerpts. Check the sources for important facts.</p></div>",
        unsafe_allow_html=True,
    )

    if settings.is_demo:
        # Defense in depth: only allowlisted documents can enter demo answers.
        documents = _demo_documents(documents)
    documents_by_id = {document.doc_id: document for document in documents}

    def scope_label(scope_value: str) -> str:
        if scope_value == ALL_DOCUMENTS_SCOPE:
            return "All Documents"
        document = documents_by_id.get(scope_value)
        return (
            f"{document.filename} ({document.doc_id[:8]})"
            if document
            else scope_value
        )

    if settings.is_demo:
        valid_scopes = [document.doc_id for document in documents]
        if valid_scopes and st.session_state.get(CHAT_SCOPE_KEY) not in valid_scopes:
            st.session_state[CHAT_SCOPE_KEY] = valid_scopes[0]
        if valid_scopes:
            selected_scope = st.selectbox(
                "Chat with",
                options=valid_scopes,
                key=CHAT_SCOPE_KEY,
                format_func=scope_label,
                help="Choose one approved demo document.",
                disabled=not index_ready,
            )
        else:
            selected_scope = None
            st.session_state.pop(CHAT_SCOPE_KEY, None)
        names = ", ".join(document.filename for document in documents) or "not loaded"
        st.markdown(
            f'<div class="di-status-copy">Demo documents: '
            f'<strong>{_safe(names)}</strong>. '
            "Questions are limited to the selected document.</div>",
            unsafe_allow_html=True,
        )
        scope_doc_id = selected_scope
        chat_enabled = index_ready and selected_scope is not None
    else:
        valid_scopes = [ALL_DOCUMENTS_SCOPE] + [
            document.doc_id for document in documents
        ]
        if st.session_state.get(CHAT_SCOPE_KEY) not in valid_scopes:
            # The previously selected document was deleted or is no longer listed.
            st.session_state[CHAT_SCOPE_KEY] = ALL_DOCUMENTS_SCOPE

        selected_scope = st.selectbox(
            "Chat with",
            options=valid_scopes,
            key=CHAT_SCOPE_KEY,
            format_func=scope_label,
            help="Choose All Documents or one PDF. One PDF restricts search to that document only.",
            disabled=not index_ready,
        )
        scope_doc_id = (
            None if selected_scope == ALL_DOCUMENTS_SCOPE else selected_scope
        )
        chat_enabled = index_ready

    previous_scope = st.session_state.get(CHAT_SCOPE_HISTORY_KEY, ALL_DOCUMENTS_SCOPE)
    if previous_scope != selected_scope:
        # Do not send answers from another document scope to the model.
        st.session_state.history = []
    st.session_state[CHAT_SCOPE_HISTORY_KEY] = selected_scope

    pending_question = st.session_state.pop("pending_question", None)
    if not st.session_state.messages and not pending_question:
        _render_chat_empty_state(
            index_ready, documents, is_demo=settings.is_demo
        )

    for message in st.session_state.messages:
        avatar = "👤" if message["role"] == "user" else "🤖"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    with st.form("chat_composer", clear_on_submit=True, enter_to_submit=True, border=False):
        input_col, send_col = st.columns([8, 1], vertical_alignment="bottom")
        with input_col:
            typed = st.text_input(
                "Ask a question about your documents",
                placeholder="Ask a question about your documents...",
                key="chat_question",
                label_visibility="collapsed",
                disabled=not chat_enabled,
            )
        with send_col:
            submitted = st.form_submit_button(
                "Send",
                type="primary",
                icon=":material/arrow_upward:",
                use_container_width=True,
                disabled=not chat_enabled,
            )
    question = pending_question
    if submitted and typed and typed.strip():
        question = typed.strip()
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    try:
        with st.spinner("Searching your documents..."):
            stream = pipeline.stream_answer(
                question,
                list(st.session_state.history),
                doc_id=scope_doc_id,
            )
    except Exception as exc:
        st.error(f"Could not answer the question: {exc}")
        return

    with st.chat_message("assistant", avatar="🤖"):
        answer_placeholder = st.empty()
        try:
            with answer_placeholder.container():
                streamed_text = st.write_stream(_pace_answer_stream(stream)) or ""
        except Exception as exc:
            # Keep partial text if any, but do not save an incomplete answer.
            st.error(f"Could not answer the question: {exc}")
            return

        answer = stream.answer
        if answer is None:
            st.error(
                "Could not answer the question: Gemini returned an empty answer. Try again."
            )
            return

        # Citation sanitization can remove or change text after streaming.
        if streamed_text.strip() != answer.text:
            answer_placeholder.markdown(answer.text)

        sources = [(source.filename, source.page) for source in answer.sources]
        if sources:
            render_sources(sources)

    # Append exactly once, after the stream completes, then rerun to render
    # the saved message. Reruns read session_state and do not call Gemini again.
    st.session_state.messages.append(
        {"role": "assistant", "content": answer.text, "sources": sources}
    )

    max_turns = settings.history_max_turns
    if max_turns > 0:
        st.session_state.history.append(
            ChatTurn(question=question, answer=answer.text)
        )
        st.session_state.history = st.session_state.history[-max_turns:]
    else:
        st.session_state.history = []
    st.rerun()


def main() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)
    try:
        settings, pipeline = get_resources()
    except Exception as exc:
        st.error(f"Cannot start: {exc}")
        st.info(
            "For local runs, copy `.env.example` to `.env` and set `GEMINI_API_KEY` "
            "and `PINECONE_API_KEY`. For Streamlit Community Cloud, add them to "
            "the app secrets, then reload this page."
        )
        return

    _init_state()

    index_ready = False
    index_problem: str | None = None
    index_missing = False
    info: dict | None = None
    try:
        info = pipeline.index_status()
        if info is None:
            index_problem = "The Pinecone index does not exist yet."
            index_missing = True
        else:
            pipeline.ensure_index(create=False)
            index_ready = True
    except Exception as exc:
        index_problem = str(exc).strip() or "Could not read the Pinecone index status."

    documents, doc_error = _fetch_documents(pipeline, index_ready)
    if settings.is_demo:
        documents = _demo_documents(documents)

    st.markdown('<div id="dashboard-section" class="di-page-anchor"></div>', unsafe_allow_html=True)
    uploaded_changed, updated_docs, updated_error = _render_hero(
        settings, pipeline, index_ready
    )
    if uploaded_changed:
        documents, doc_error = updated_docs, updated_error

    render_sidebar(
        settings,
        pipeline,
        index_ready,
        index_problem,
        index_missing,
        documents,
        doc_error,
    )

    if index_problem and info is not None:
        st.warning(index_problem)
    _render_stats(documents, doc_error)
    _render_recent_documents(documents, doc_error, is_demo=settings.is_demo)

    st.markdown('<div class="di-page-anchor"></div>', unsafe_allow_html=True)
    _render_chat(settings, pipeline, index_ready, documents)


main()
