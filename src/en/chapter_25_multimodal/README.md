# Chapter 25: Build a Multimodal Agent

A student sends a screenshot of a Python error and asks out loud, “How do I fix this?” The screenshot shows the traceback. The recording tells you what the student wants. Your assistant needs both to answer the question.

## 🎓 Learning Objectives

You will practice six skills in this project.

- Explain which tasks a multimodal model can handle and where it can make mistakes.
- Analyze an image with a vision model and generate a new image with GPT Image.
- Turn speech into text (STT) and read a response aloud with text-to-speech (TTS).
- Combine these tools in a personal assistant that handles text, images and speech.
- Explain how an agent interacts with a graphical user interface (GUI) and where to require user confirmation.
- Analyze video frames and retrieve relevant text and images using multimodal retrieval-augmented generation (RAG).

## Chapter Structure

Build the assistant in stages. First, test image and audio inputs separately. In Section 25.4, pass both the screenshot and the recording to `process()` in the same input dictionary, using the `image` and `audio` keys. The last two sections explore how an agent can act on a screen and search across video, images and text.

| Section | Content | Difficulty |
|---------|---------|-----------|
| 25.1 Multimodal Capabilities Overview | Capabilities and application scenarios of multimodal models | ⭐⭐ |
| 25.2 Image Understanding and Generation | Analyze images with a vision model and generate images with GPT Image | ⭐⭐⭐ |
| 25.3 Voice Interaction Integration | Speech recognition and text-to-speech | ⭐⭐⭐ |
| 25.4 Practice: Multimodal Personal Assistant | Build a complete multimodal Agent | ⭐⭐⭐⭐ |
| 25.5 Computer Use and GUI Agents | Let Agents operate computers and browsers | ⭐⭐⭐⭐ |
| 25.6 Video Understanding and Multimodal RAG | Video analysis and hybrid image-text retrieval | ⭐⭐⭐⭐ |

## 🔗 Learning Path

> **Core Prerequisites**: [Chapter 3: Tool Use / Function Calling](../chapter_tools/README.md), [Chapter 13: LangGraph](../chapter_langgraph/README.md)
> Recommended but not required: [Chapter 20: Agent Evaluation and Optimization](../chapter_20_evaluation/README.md)
>
> **Related Projects**:
> - 🔨 [Chapter 23: AI Coding Assistant](../chapter_23_coding_agent/README.md)
> - 📊 [Chapter 24: Data Analysis Agent](../chapter_24_data_agent/README.md)

---

*Next: [25.1 Multimodal Capabilities Overview](./01_multimodal_overview.md)*
