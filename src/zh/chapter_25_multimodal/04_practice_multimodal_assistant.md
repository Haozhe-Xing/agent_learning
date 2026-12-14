# 25.4 实战：多模态个人助理

> **本节目标**：构建一个能处理文本、图像和语音的多模态 Agent。

![多模态个人助理架构](../svg/chapter_25_multimodal_04_assistant.svg)

---

## 完整实现

本节是组件组装练习。将[§25.2](./02_image_understanding.md)和[§25.3](./03_voice_interaction.md)中的四个组件类存入下方导入语句对应的模块，不要复制组件末尾的示例调用。执行 `python -m pip install openai langchain-openai httpx`、设置 `OPENAI_API_KEY`，再运行组装后的脚本。只选择你愿意发送给模型服务的图片。

```python
"""
多模态个人助理 —— 支持文本、图像、语音输入
"""
import asyncio
from langchain_openai import ChatOpenAI

from vision_tool import VisionTool
from image_generator import ImageGenerator
from speech_to_text import SpeechToText
from text_to_speech import TextToSpeech


class MultimodalAssistant:
    """多模态个人助理"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4.1", temperature=0.7)
        self.vision = VisionTool()
        self.image_gen = ImageGenerator()
        self.stt = SpeechToText()
        self.tts = TextToSpeech(voice="nova")
        
        self.history = []  # 对话历史
    
    async def process(self, user_input: dict) -> dict:
        """处理多模态输入
        
        Args:
            user_input: {
                "text": "可选的文字",
                "image": "可选的图片路径",
                "audio": "可选的语音路径"
            }
        
        Returns:
            {
                "text": "文字回复",
                "image": "可选的图片路径",
                "audio": "可选的语音路径"
            }
        """
        
        # 1. 统一转为文本
        text_input = await self._unify_input(user_input)
        print(f"📝 理解为: {text_input}")
        
        # 2. 判断需要哪种输出
        image_path = user_input.get("image")
        output_type = "image_analysis" if image_path else await self._classify_output(text_input)
        
        # 3. 处理并生成回复
        result = {"text": "", "image": None, "audio": None}
        
        if output_type == "image_generation":
            # 需要生成图片
            urls = self.image_gen.generate(text_input)
            result["text"] = "已为您生成图片 ✨"
            result["image"] = urls[0] if urls else None
            
        elif output_type == "image_analysis":
            # 分析图片
            if not image_path:
                result["text"] = "请提供需要分析的图片。"
            else:
                try:
                    result["text"] = self.vision.analyze_local_image(
                        image_path, text_input
                    )
                except OSError:
                    result["text"] = f"无法读取图片文件： {image_path}"

        else:
            # 普通文本对话
            self.history.append({"role": "user", "content": text_input})
            
            response = await self.llm.ainvoke(self.history)
            result["text"] = response.content
            
            self.history.append({
                "role": "assistant", "content": result["text"]
            })
        
        # 4. 如果是语音输入，也生成语音回复
        if user_input.get("audio"):
            audio_path = self.tts.speak(result["text"])
            result["audio"] = audio_path
        
        return result
    
    async def _unify_input(self, user_input: dict) -> str:
        """将多模态输入统一为文本"""
        parts = []
        
        if user_input.get("audio"):
            # 语音转文字
            text = self.stt.transcribe(user_input["audio"])
            parts.append(text)
        
        if user_input.get("text"):
            parts.append(user_input["text"])
        
        if user_input.get("image") and not parts:
            parts.append("请描述这张图片")
        
        return " ".join(parts)
    
    async def _classify_output(self, text: str) -> str:
        """判断应该输出什么类型"""
        
        # 简单的关键词判断
        if any(kw in text for kw in ["生成图片", "画一", "创建图像", "设计一"]):
            return "image_generation"
        elif any(kw in text for kw in ["分析图片", "看看这张", "图片里"]):
            return "image_analysis"
        else:
            return "text"


def parse_command(raw_input: str) -> dict:
    user_input = {"text": None, "image": None, "audio": None}
    if raw_input.startswith("img:"):
        image_path = raw_input[4:].strip()
        if not image_path:
            raise ValueError("用法：img:<图片路径>")
        user_input["image"] = image_path
        user_input["text"] = "请分析这张图片"
    elif raw_input.startswith("gen:"):
        user_input["text"] = "生成图片: " + raw_input[4:].strip()
    else:
        user_input["text"] = raw_input
    return user_input


async def main():
    """交互式多模态助理"""
    
    print("🌟 多模态个人助理")
    print("=" * 40)
    print("命令说明：")
    print("  直接输入文字 → 文字对话")
    print("  img:<路径>    → 分析图片")
    print("  gen:<描述>    → 生成图片")
    print("  quit          → 退出")
    print()
    
    assistant = MultimodalAssistant()
    
    while True:
        raw_input = input("你: ").strip()
        
        if raw_input.lower() in ("quit", "exit", "q"):
            print("👋 再见！")
            break
        
        if not raw_input:
            continue
        
        # 解析输入类型
        try:
            user_input = parse_command(raw_input)
        except ValueError as exc:
            print(exc)
            continue

        result = await assistant.process(user_input)
        
        # 展示结果
        print(f"\n🤖: {result['text']}")
        if result.get("image"):
            print(f"🖼️  图片: {result['image']}")
        if result.get("audio"):
            print(f"🔊 语音: {result['audio']}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
```

---

## 验证图片路由

准备一个名为 `receipt.jpg` 的本地图片样本，输入 `img:receipt.jpg`。应用根据明确的图片字段调用 `VisionTool.analyze_local_image`；终端上显示的提示词不是分流条件。§25.2 的组件将真实读取图片文件，并将图片数据和提示词一起发送给模型。返回内容取决于你提供的图片；文件不存在时应提示读取失败，不会降级为纯文本票据分析。

---

## 小结

| 功能 | 实现方式 |
|------|---------|
| 文本对话 | GPT-4.1 + 对话历史 |
| 图像分析 | GPT-4.1 Vision API |
| 图像生成 | DALL-E 3 |
| 语音识别 | Whisper |
| 语音合成 | TTS-1 |
| 多模态融合 | 统一输入→分类→路由→输出 |

> 🎓 **本章总结**：多模态 Agent 让 AI 不再局限于文字交互。通过整合视觉理解、图像生成、语音识别和合成，我们构建了一个更自然、更强大的个人助理。

> 🎉 **全书总结**：从第1章的基本概念，到第25章的多模态实战，你已经走完了 Agent 开发的完整学习路径。你学会了工具调用、记忆系统、规划推理、RAG、多 Agent 协作、安全部署等核心技术。现在，去构建你自己的 Agent 应用吧！

---

[附录 A：常用 Prompt 模板大全](../appendix/prompt_templates.md)
