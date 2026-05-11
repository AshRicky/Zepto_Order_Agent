import os
import asyncio
import json
from google import generativeai as genai
from mcp import ClientSession
from mcp.client.sse import sse_client
from grocery_list import DEFAULT_PROMPT

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
ZEPTO_OAUTH_TOKEN = os.environ["ZEPTO_OAUTH_TOKEN"]
ZEPTO_MCP_URL = "https://mcp.zepto.com/sse"

genai.configure(api_key=GEMINI_API_KEY)

async def run_grocery_agent(prompt: str):
    async with sse_client(
        url=ZEPTO_MCP_URL,
        headers={"Authorization": f"Bearer {ZEPTO_OAUTH_TOKEN}"}
    ) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_result = await session.list_tools()
            gemini_tools = [
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.inputSchema
                }
                for t in tools_result.tools
            ]

            model = genai.GenerativeModel(
                model_name="gemini-1.5-flash",
                system_instruction="""You are a smart grocery assistant for Zepto.
                Use the tools to search items, pick best value, add to cart, and place order.
                Never exceed the budget if mentioned.""",
                tools=[{"function_declarations": gemini_tools}]
            )

            chat = model.start_chat()
            messages = [prompt]

            print(f"\n🛒 Prompt: {prompt}\n")

            while True:
                response = chat.send_message(messages)
                candidate = response.candidates[0].content

                tool_calls = [
                    p for p in candidate.parts
                    if hasattr(p, "function_call") and p.function_call
                ]

                if not tool_calls:
                    final = " ".join(
                        p.text for p in candidate.parts if hasattr(p, "text")
                    )
                    print(f"\n✅ Done:\n{final}")
                    break

                messages = []
                for p in candidate.parts:
                    if hasattr(p, "function_call") and p.function_call:
                        fc = p.function_call
                        print(f"🔧 {fc.name}({dict(fc.args)})")
                        result = await session.call_tool(fc.name, arguments=dict(fc.args))
                        result_content = result.content[0].text if result.content else "{}"
                        print(f"   → {result_content[:200]}")
                        messages.append({
                            "function_response": {
                                "name": fc.name,
                                "response": json.loads(result_content)
                            }
                        })

if __name__ == "__main__":
    prompt = input("What should I order? (Enter to use default) → ").strip()
    if not prompt:
        prompt = DEFAULT_PROMPT
    asyncio.run(run_grocery_agent(prompt))