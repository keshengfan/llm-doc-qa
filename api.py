from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI

app = FastAPI(title="LLM Doc QA API")


class QARequest(BaseModel):
    text: str
    question: str


class QAResponse(BaseModel):
    answer: str
    sources: list[str]


@app.post("/qa", response_model=QAResponse)
def qa(req: QARequest, x_api_key: str = Header(...)):
    if not req.text.strip() or not req.question.strip():
        raise HTTPException(status_code=400, detail="text 和 question 不能为空")

    chunk_size, overlap = 500, 50
    chunks = [
        req.text[i:i + chunk_size]
        for i in range(0, len(req.text), chunk_size - overlap)
        if req.text[i:i + chunk_size].strip()
    ]

    vectorizer = TfidfVectorizer(tokenizer=jieba.lcut, token_pattern=None)
    tfidf = vectorizer.fit_transform(chunks)

    q_vec = vectorizer.transform([req.question])
    sims = cosine_similarity(q_vec, tfidf).flatten()
    top_idx = sims.argsort()[::-1][:3]
    retrieved = [chunks[i] for i in top_idx if sims[i] > 0]

    if not retrieved:
        return QAResponse(answer="资料中没有相关信息", sources=[])

    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(retrieved))
    prompt = f"""请仅根据下面资料回答问题。
如果资料不足以回答，请明确说“资料中没有相关信息”。
回答中请用 [1][2] 标注引用来源。

资料：
{context}

问题：{req.question}"""

    client = OpenAI(api_key=x_api_key, base_url="https://api.deepseek.com")
    resp = client.chat.completions.create(
        model="deepseek-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return QAResponse(
        answer=resp.choices[0].message.content,
        sources=retrieved,
    )