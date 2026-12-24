import time
import asyncio
import sys
from typing import List, Dict, Any, Tuple
import json
from pathlib import Path
import shutil
import httpx

from tqdm import tqdm
from vllm import SamplingParams
from ucm.logger import init_logger

logger = init_logger(__name__)

async def process_request(
    client, model_name, message, sampling_params,
    req_id, semaphore, pbar
):
    payload = {
        "model": model_name,
        "messages": message,
        **sampling_params,
        "stream": True,
    }

    async with semaphore:
        start = time.perf_counter()
        ttft = None
        text = ""

        try:
            async with client.stream(
                "POST", "/v1/chat/completions", json=payload
            ) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue

                    data = line[6:]
                    if data == "[DONE]":
                        break

                    chunk = json.loads(data)
                    choices = chunk.get("choices", [])
                    if not choices:
                        continue

                    content = choices[0]["delta"].get("content")
                    if not content:
                        continue

                    if ttft is None:
                        ttft = time.perf_counter() - start

                    text += content

        finally:
            total_time = time.perf_counter() - start
            pbar.update(1)

        return {
            "id": req_id,
            "text": text,
            "ttft": ttft,
            "total_time": total_time,
        }

def sampling_params_to_dict(params: Any) -> Dict[str, Any]:
    """
    将 vLLM 的 SamplingParams 对象转换为 OpenAI API 兼容的字典
    """
    # 提取 API 常用字段，过滤掉 vLLM 内部私有属性
    # 也可以简单使用 vars(params) 或 asdict(params)
    return {
        "temperature": params.temperature,
        "top_p": params.top_p,
        "max_tokens": params.max_tokens,
        "seed": params.seed,
        "ignore_eos": getattr(params, "ignore_eos", False),
        "stop": getattr(params, "stop", None),
        # 如果有其他需要的参数可以继续添加
    }

def read_sample(line):
    meta = json.loads(line)
    question = (
        "现在请基于上面的文章回答下面的问题，只告诉我答案，"
        "不要输出任何其他字词。\n\n问题：" + meta["input"]
    )
    answers = meta["answers"]
    answer = answers[0] if isinstance(answers, list) else answers
    return meta["context"], question, answer

async def run_loong_benchmark(
        client: httpx.AsyncClient,
        model_name: str,
        test_params: "SamplingParams",
        semaphore: asyncio.Semaphore,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]: 

    print("=== Loong Online Bench Phase (Server Mode) ===")
    messages = []

    with open("/root/unified-cache-management/kvb_examples/data/multifieldqa_zh_sw.jsonl", "r") as f:
        lines = f.readlines()
    
    # 2. 准备任务数据
    sys_prompt = "阅读以下文字并用中文简短回答：\n"
    test_cnt = 100

    for i in range(test_cnt):
        # 连续三个样本：1、2、3；下一组变成 2、3、4
        doc1, question1, answer1 = read_sample(lines[i])
        doc2, question2, answer2 = read_sample(lines[i + 1])
        doc3, question3, answer3 = read_sample(lines[i + 2])

        # 每组添加唯一前缀，避免跨组 KVB chunk 复用
        # 同组内相同文档保持一致，允许正常复用
        # prefix = f"[资料组{i:03d}]\n"
        # doc1 = prefix + doc1
        # doc2 = prefix + doc2
        # doc3 = prefix + doc3

        system = {"role": "system", "content": sys_prompt}

        # Request 1：样本1
        request_1 = [
            system,
            {"role": "user", "content": doc1},
            {"role": "user", "content": question1},
        ]

        # Request 2：样本2
        request_2 = [
            system,
            {"role": "user", "content": doc2},
            {"role": "user", "content": question2},
        ]

        # Request 3：样本3
        request_3 = [
            system,
            {"role": "user", "content": doc3},
            {"role": "user", "content": question3},
        ]

        # Request 4：样本1 + 历史回答1 + 样本2
        request_4 = request_1 + [
            {"role": "assistant", "content": "</think>\n" + answer1},
            {"role": "user", "content": doc2},
            {"role": "user", "content": question2},
        ]

        # Request 5：样本1 + 历史回答1 + 样本2
        #           + 历史回答2 + 样本3
        request_5 = request_4 + [
            {"role": "assistant", "content": "</think>\n" + answer2},
            {"role": "user", "content": doc3},
            {"role": "user", "content": question3},
        ]

        messages.extend([
            request_1,
            request_2,
            request_3,
            request_4,
            request_5,
        ])


    # 3. 准备采样参数字典
    # HTTP 传输必须是 JSON 格式
    sampling_dict = sampling_params_to_dict(test_params)

    # 4. 创建任务
    pbar = tqdm(total=len(messages), desc="Inferencing")
    tasks = []

    start_t = time.perf_counter()
    for i, message in enumerate(messages):
        # 修改点：传入 client 和 model_name，以及转换后的参数字典
        # 每个请求独立使用一份采样参数
        sampling_params = dict(sampling_dict)
        task = asyncio.create_task(
            process_request(
                client=client,
                model_name=model_name,
                message=message,
                sampling_params=sampling_dict,
                req_id=f"case_{i}",
                semaphore=semaphore,
                pbar=pbar
            )
        )
        tasks.append(task)
        
        # 控制任务发起的间隔
        # await asyncio.sleep(0.01)
    
    # 5. 等待所有任务执行完毕
    results = await asyncio.gather(*tasks)
    total_time = time.perf_counter() - start_t
    pbar.close()
    
    return results, total_time

async def main_async() -> None:

    # --- 1. 测试基础配置 ---
    # 根据你的描述设置 Server 地址和模型名称
    server_base_url = sys.argv[1]
    model_name = sys.argv[2]
    
    temperature = 0
    top_p = 0.95
    max_decode_len = 8192 # 请根据需求调整
    concurrency_limit = 1
    
    semaphore = asyncio.Semaphore(concurrency_limit)
    
    # --- 2. 初始化 HTTP 客户端并执行任务 ---
    # 使用限制连接池以防并发过高导致 socket 耗尽
    limits = httpx.Limits(max_connections=concurrency_limit, max_keepalive_connections=concurrency_limit)
    
    async with httpx.AsyncClient(base_url=server_base_url, limits=limits, timeout=None) as client:
        test_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_decode_len,     # 1024
        )
        
        results, total_time = await run_loong_benchmark(
            client=client,
            model_name=model_name,
            test_params=test_params,
            semaphore=semaphore
        )
    for result in results:
        print(result)
    with open("test_pc_kvb_mfqa_beta_selective_recomp256_block1536_chunk2.jsonl", "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

if __name__ == "main":
    asyncio.run(main_async())