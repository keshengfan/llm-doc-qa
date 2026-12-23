import streamlit as st
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI

st.set_page_config(page_title="LLM 文档问答 MVP", layout="centered")
st.title("LLM 文档问答 MVP")

with st.sidebar:
    api_key = st.text_input("DeepSeek API Key", type="password")
    uploaded_files = st.file_uploader(
        "上传 txt / md 文件", type=["txt", "md"], accept_multiple_files=True
    )
    top_k = st.slider("检索片段数 Top-K", min_value=1, max_value=5, value=3)
    if st.button("清空"):
        st.session_state.clear()
        st.rerun()


def load_and_chunk(files, chunk_size=500, overlap=50):
    chunks = []
    for f in files:
        text = f.read().decode("utf-8", errors="replace")
        for i in range(0, len(text), chunk_size - overlap):
            piece = text[i:i + chunk_size]
            if piece.strip():
                chunks.append({"file": f.name, "text": piece})
    return chunks


if uploaded_files:
    file_key = tuple(f.name for f in uploaded_files)
    if st.session_state.get("file_key") != file_key:
        with st.spinner("正在切分并建立索引..."):
            chunks = load_and_chunk(uploaded_files)
            texts = [c["text"] for c in chunks]
            vectorizer = TfidfVectorizer(
                tokenizer=jieba.lcut, token_pattern=None
            )
            tfidf_matrix = vectorizer.fit_transform(texts)
            st.session_state.chunks = chunks
            st.session_state.vectorizer = vectorizer
            st.session_state.tfidf_matrix = tfidf_matrix
            st.session_state.file_key = file_key
        st.success(f"已索引 {len(chunks)} 个片段")
else:
    st.info("请先在左侧上传 txt 或 md 文件")

query = st.text_input("输入你的问题")
ask = st.button("提问")

if ask:
    if not api_key:
        st.warning("请在左侧填写 DeepSeek API Key")
    elif "chunks" not in st.session_state:
        st.warning("请先上传文档")
    elif not query.strip():
        st.warning("请输入问题")
    else:
        q_vec = st.session_state.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, st.session_state.tfidf_matrix).flatten()
        top_idx = sims.argsort()[::-1][:top_k]
        retrieved = [
            (int(i), float(sims[i]), st.session_state.chunks[i])
            for i in top_idx
            if sims[i] > 0
        ]

        if not retrieved:
            st.warning("文档中没有检索到相关内容")
        else:
            context = "\n\n".join(
                f"[{idx + 1}] 来源：{c['file']}\n{c['text']}"
                for idx, (_, _, c) in enumerate(retrieved)
            )
            prompt = f"""请仅根据下面资料回答问题。
如果资料不足以回答，请明确说“资料中没有相关信息”。
回答中请用 [1][2] 标注引用来源。

资料：
{context}

问题：{query}"""

            client = OpenAI(
                api_key=api_key,
                base_url="https://api.deepseek.com",
            )
            with st.spinner("思考中..."):
                resp = client.chat.completions.create(
                    model="deepseek-flash",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                )
            answer = resp.choices[0].message.content

            st.markdown("### 回答")
            st.markdown(answer)

            st.markdown("### 引用来源")
            for num, (chunk_idx, score, c) in enumerate(retrieved, 1):
                with st.expander(f"[{num}] 相似度 {score:.3f} | {c['file']}"):
                    st.text(c["text"])