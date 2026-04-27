from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import requests

# 从环境变量获取 DashScope API 密钥
api_key = os.getenv("DASHSCOPE_API_KEY")

app = FastAPI()

# 获取端口，默认为 8000
port = int(os.getenv("PORT", "8000"))

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该设置具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件目录
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    message = data.get("message", "")
    
    if not message:
        return {"response": "请输入问题"}
    
    try:
        # 检查 API 密钥是否设置
        if not api_key:
            return {"response": "错误：未设置 DASHSCOPE_API_KEY 环境变量"}
        
        # 调用 DashScope API
        url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        payload = {
            "model": "qwen-turbo",
            "input": {
                "messages": [
                    {"role": "system", "content": "你是一个客服机器人，友好地回答用户的问题。"},
                    {"role": "user", "content": message}
                ]
            },
            "parameters": {
                "max_tokens": 1000
            }
        }
        response = requests.post(url, headers=headers, json=payload)
        response_data = response.json()
        
        if "output" in response_data and "text" in response_data["output"]:
            answer = response_data["output"]["text"]
            return {"response": answer}
        else:
            return {"response": f"API 响应错误：{response_data}"}
    except Exception as e:
        return {"response": f"出错了：{str(e)}"}

@app.get("/")
async def root():
    return {"message": "客服机器人 API"}