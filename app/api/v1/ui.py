import chainlit as cl

from app.core.dependencies import get_rag_use_case


@cl.on_chat_start
async def start():
    await cl.Message(
        content="Hi! I'm the KPN RAG assistant. Ask me anything about the KPN Annual Report or CLA."
    ).send()


@cl.on_message
async def main(message: cl.Message):
    use_case = get_rag_use_case()

    async with cl.Step(name="Searching information about KPN"):
        result = await use_case.answer(message.content)

    content = result.answer
    if result.sources:
        sources_md = "\n".join(
            f"- {s.source} (page {s.page_number})" if s.page_number else f"- {s.source}"
            for s in result.sources
        )
        content += f"\n\n**Sources:**\n{sources_md}"

    await cl.Message(content=content).send()
