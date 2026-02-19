import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))

import chainlit as cl
from core.dependencies import get_agent_service


@cl.on_chat_start
async def start():
    await cl.Message(
        content="Hi! I'm the KPN RAG assistant. Ask me anything about the KPN Annual Report or CLA."
    ).send()


@cl.on_message
async def main(message: cl.Message):
    service = get_agent_service()

    async with cl.Step(name="Searching KPN documents"):
        response = await service.answer(message.content)

    elements = []
    if response.sources:
        sources_md = "\n".join(f"- {s}" for s in response.sources)
        elements.append(cl.Text(name="Sources", content=sources_md, display="inline"))

    await cl.Message(content=response.answer, elements=elements).send()
