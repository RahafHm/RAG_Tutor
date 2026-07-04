import streamlit as st
from langchain_helper import execute_user_query, update_retriever
from create_db import process_uploaded_files
import json, os   # 🔹 لإدارة الحفظ في ملف JSON

# ====== Page Configuration ======
st.set_page_config(
    page_title="SVU Chat Assistant 💬", 
    page_icon="📚", 
    layout="wide"  
)

# ====== ملف لحفظ المحادثة ======
CHAT_FILE = "chat_history.json"

# ====== دالة لتحميل المحادثة من ملف JSON ======
def load_chat():
    if os.path.exists(CHAT_FILE):
        with open(CHAT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        return [
            {"role": "assistant", "content": "👋 مرحباً! أنا مساعدك في جامعة SVU. كيف يمكنني مساعدتك اليوم؟"}
        ]

# ====== JSON لحفظ المحادثة في ملف  ======
def save_chat():
    with open(CHAT_FILE, "w", encoding="utf-8") as f:
        json.dump(st.session_state.messages, f, ensure_ascii=False, indent=2)

# ====== مسح المحادثة ======
def clear_chat():
    st.session_state.messages = [
        {"role": "assistant", "content": "👋 مرحباً! تم مسح المحادثة. كيف يمكنني مساعدتك اليوم؟"}
    ]
    save_chat()

# ====== Header and Title ======
st.title("SVU Chat Assistant 💬")
st.markdown("مساعدك الذكي للإجابة على أسئلتك من ملفاتك ووثائقك الخاصة بجامعة SVU. **فقط قم بتحميل ملفاتك وابدأ المحادثة!**")

# ====== Sidebar for File Upload and Controls ======
with st.sidebar:
    st.header("Upload Files 📁")
    st.markdown("تحميل ملفات PDF لتحديث قاعدة البيانات.")
    uploaded_files = st.file_uploader(
        "", 
        type="pdf", 
        accept_multiple_files=True, 
        label_visibility="collapsed"
    )
    if uploaded_files:
        with st.spinner("Processing files and updating knowledge base..."):
            process_uploaded_files(uploaded_files)
            update_retriever()
        st.success(f"Successfully uploaded {len(uploaded_files)} file(s) and updated the knowledge base! ✅")

    # زر لمسح المحادثة
    st.markdown("---")
if st.button("🗑️ مسح المحادثة", use_container_width=True):
    clear_chat()
    st.success("✅ تم مسح المحادثة")


# ====== Chat History Initialization ======
if "messages" not in st.session_state:
    st.session_state.messages = load_chat()   # 🔹 تحميل المحادثة من JSON

# ====== Display Chat Messages ======
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"], unsafe_allow_html=True)

# ====== User Input Handling ======
query_text = st.chat_input("أدخل سؤالك هنا...")
if query_text:
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(query_text)
    
    st.session_state.messages.append({"role": "user", "content": query_text})
    save_chat()   # 🔹 حفظ بعد كل رسالة

    with st.chat_message("assistant"):
        with st.spinner("Searching for an answer..."):
            response = execute_user_query(query_text)
            
            if isinstance(response, dict):
                answer = response.get("answer", "I couldn't find an answer to that.")
                
                # Check for source and format the response
                source_note = "🌐 **معرفة عامة**"
                if response.get("context") and response["context"] != "General knowledge (no context used)":
                    if response["context"].strip() and response["context"].lower() != "general knowledge (no context used)":
                       source_note = "📄 **من مستنداتك**"
                
                full_response = f"{answer}\n\n---\n<span style='font-size: 0.8em; color: gray;'>{source_note}</span>"
                st.markdown(full_response, unsafe_allow_html=True)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                save_chat()   
            else:
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                save_chat()
