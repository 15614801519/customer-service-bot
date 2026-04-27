import os
import numpy as np
from openai import OpenAI

# 你自己写的余弦相似度函数
def cosine_similarity(vector_a, vector_b):
    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)
    return np.dot(vector_a, vector_b) / (
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )

# 阿里云百炼客户端
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),  # 没有环境变量就直接写 api_key="sk-..."
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 目标句子：我们要找和它最像的句子
target_text = "语义向量有哪些作用"

# 你要的4句文本
texts = [
    "我喜欢自然语言处理，尤其是大语言模型。",
    "大模型可以完成文本生成、摘要和问答任务。",
    "今天学校食堂的红烧肉很好吃。",
    "语义向量可以用来计算两个句子的相似度。",
]

# 获取向量函数
def get_embedding(text):
    resp = client.embeddings.create(
        model="text-embedding-v4",
        input=text,
        dimensions=1024,
        encoding_format="float"
    )
    return resp.data[0].embedding

# 1. 获取目标句向量
target_vec = get_embedding(target_text)

# 2. 计算每一句与目标句的相似度
similarities = []
for text in texts:
    text_vec = get_embedding(text)
    sim = cosine_similarity(target_vec, text_vec)
    similarities.append((text, sim))

# 3. 按相似度从高到低排序
similarities.sort(key=lambda x: x[1], reverse=True)

# 4. 输出结果
print("🔍 目标句子：", target_text)
print("="*60)

for text, score in similarities:
    print(f"相似度：{score:.4f} | {text}")

# 5. 找出最相似的句子
best_text, best_score = similarities[0]
print("\n✅ 语义最相似的句子是：")
print(f"【{best_text}】")
print(f"相似度：{best_score:.4f}")