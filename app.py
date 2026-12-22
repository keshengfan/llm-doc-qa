import streamlit as st
from openai import OpenAI

st.title("LLM 文档问答助手 MVP")

api_key = st.sidebar.text_input("DeepSeek API Key", type="password")

if not api_key:
    st.info("请在左侧边栏输入 DeepSeek API Key")
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

question = st.text_input("测试问题：", value="你好，请回复：API已接通")

if st.button("发送测试"):
    with st.spinner("思考中..."):
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": question}]
            )
            st.success("调用成功！")
            st.write(response.choices[0].message.content)
        except Exception as e:
            st.error(f"调用失败：{e}")