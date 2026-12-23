markdown
# llm-doc-qa

基于 Streamlit + FastAPI + DeepSeek API 的最小文档问答项目，支持上传 txt/md 文档、切分检索并生成带引用来源的回答。

## 功能

- 上传 `.txt` / `.md` 文档
- 文档切分与 TF-IDF 关键词检索（jieba 中文分词）
- 检索 Top-3 片段，调用 DeepSeek 生成回答
- 回答中标注引用编号，并展示对应原文
- 提供 FastAPI `/qa` 接口

## 技术栈

- Python 3.12
- Streamlit
- FastAPI + Uvicorn
- scikit-learn（TF-IDF / cosine similarity）
- jieba
- OpenAI SDK（DeepSeek API）

## 项目结构

- `app.py`：Streamlit 文档问答页面
- `api.py`：FastAPI 后端接口
- `test.txt`：测试用示例文档

## 运行方式

安装依赖：

```bash
pip install streamlit openai scikit-learn jieba fastapi uvicorn
启动网页界面：

bash
streamlit run app.py
启动 FastAPI 接口：

bash
uvicorn api:app --reload --port 8000
打开 http://127.0.0.1:8000/docs 可测试 /qa 接口。

说明
API Key 不写入代码：Streamlit 在侧边栏输入，FastAPI 通过请求头 x-api-key 传入。

当前为最小 MVP，使用简单切分 + TF-IDF 检索，后续可替换为向量检索。