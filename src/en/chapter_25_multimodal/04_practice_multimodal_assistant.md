# 25.4 Practice: Multimodal Personal Assistant

> **Section Goal**: Build a multimodal Agent that can handle text, image, and voice input.

![Multimodal Personal Assistant Architecture](../svg/chapter_25_multimodal_04_assistant.svg)

---

## Complete Implementation

This is an assembly exercise. Save the four component classes shown in [§25.2](./02_image_understanding.md) and [§25.3](./03_voice_interaction.md) in the modules named in the imports below; omit example calls from those modules. Use `python -m pip install openai langchain-openai httpx`, set `OPENAI_API_KEY`, and run the assembled script. Only use an image you are willing to send to the configured model provider.

```python
"""
Multimodal Personal Assistant — supports text, image, and voice input
"""
import asyncio
from langchain_openai import ChatOpenAI

from vision_tool import VisionTool
from image_generator import ImageGenerator
from speech_to_text import SpeechToText
from text_to_speech import TextToSpeech


class MultimodalAssistant:
    """Multimodal personal assistant"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
        self.vision = VisionTool()
        self.image_gen = ImageGenerator()
        self.stt = SpeechToText()
        self.tts = TextToSpeech(voice="nova")
        
        self.history = []  # Conversation history
    
    async def process(self, user_input: dict) -> dict:
        """Process multimodal input
        
        Args:
            user_input: {
                "text": "optional text",
                "image": "optional image path",
                "audio": "optional audio path"
            }
        
        Returns:
            {
                "text": "text reply",
                "image": "optional image path",
                "audio": "optional audio path"
            }
        """
        
        # 1. Unify to text
        text_input = await self._unify_input(user_input)
        print(f"📝 Understood as: {text_input}")
        
        # 2. Determine what type of output is needed
        image_path = user_input.get("image")
        output_type = "image_analysis" if image_path else await self._classify_output(text_input)
        
        # 3. Process and generate reply
        result = {"text": "", "image": None, "audio": None}
        
        if output_type == "image_generation":
            # Need to generate an image
            urls = self.image_gen.generate(text_input)
            result["text"] = "Image generated for you ✨"
            result["image"] = urls[0] if urls else None
            
        elif output_type == "image_analysis":
            # Analyze image
            if not image_path:
                result["text"] = "Please provide the image you want to analyze."
            else:
                try:
                    result["text"] = self.vision.analyze_local_image(
                        image_path, text_input
                    )
                except OSError:
                    result["text"] = f"Cannot read the image file: {image_path}"

        else:
            # Regular text conversation
            self.history.append({"role": "user", "content": text_input})
            
            response = await self.llm.ainvoke(self.history)
            result["text"] = response.content
            
            self.history.append({
                "role": "assistant", "content": result["text"]
            })
        
        # 4. If voice input, also generate voice reply
        if user_input.get("audio"):
            audio_path = self.tts.speak(result["text"])
            result["audio"] = audio_path
        
        return result
    
    async def _unify_input(self, user_input: dict) -> str:
        """Unify multimodal input to text"""
        parts = []
        
        if user_input.get("audio"):
            # Speech to text
            text = self.stt.transcribe(user_input["audio"])
            parts.append(text)
        
        if user_input.get("text"):
            parts.append(user_input["text"])
        
        if user_input.get("image") and not parts:
            parts.append("Please describe this image")
        
        return " ".join(parts)
    
    async def _classify_output(self, text: str) -> str:
        """Determine what type of output to produce"""
        
        # Simple keyword detection
        if any(kw in text.lower() for kw in ["generate image", "draw", "create image", "design a"]):
            return "image_generation"
        elif any(kw in text.lower() for kw in ["analyze image", "look at this", "in the image", "in the picture"]):
            return "image_analysis"
        else:
            return "text"


def parse_command(raw_input: str) -> dict:
    user_input = {"text": None, "image": None, "audio": None}
    if raw_input.startswith("img:"):
        image_path = raw_input[4:].strip()
        if not image_path:
            raise ValueError("Usage: img:<path>")
        user_input["image"] = image_path
        user_input["text"] = "Please analyze this image"
    elif raw_input.startswith("gen:"):
        user_input["text"] = "generate image: " + raw_input[4:].strip()
    else:
        user_input["text"] = raw_input
    return user_input


async def main():
    """Interactive multimodal assistant"""
    
    print("🌟 Multimodal Personal Assistant")
    print("=" * 40)
    print("Commands:")
    print("  Type text directly → text conversation")
    print("  img:<path>         → analyze image")
    print("  gen:<description>  → generate image")
    print("  quit               → exit")
    print()
    
    assistant = MultimodalAssistant()
    
    while True:
        raw_input = input("You: ").strip()
        
        if raw_input.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break
        
        if not raw_input:
            continue
        
        # Parse input type
        try:
            user_input = parse_command(raw_input)
        except ValueError as exc:
            print(exc)
            continue

        result = await assistant.process(user_input)
        
        # Display results
        print(f"\n🤖: {result['text']}")
        if result.get("image"):
            print(f"🖼️  Image: {result['image']}")
        if result.get("audio"):
            print(f"🔊 Audio: {result['audio']}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
```

---

## Verify the image route

Prepare a local sample image named `receipt.jpg`. Enter `img:receipt.jpg`. The application uses the explicit image field to route the request to `VisionTool.analyze_local_image`; the sentence shown in the console is a prompt, not the routing signal. The class from §25.2 reads the file and sends its bytes with that prompt. The answer depends on the actual image. A missing file produces a readable error and does not fall back to text-only receipt analysis.

---

## Summary

| Feature | Implementation |
|---------|---------------|
| Text conversation | GPT-4o + conversation history |
| Image analysis | GPT-4o Vision API |
| Image generation | DALL-E 3 |
| Speech recognition | Whisper |
| Text-to-speech | TTS-1 |
| Multimodal fusion | Unified input → classify → route → output |

> 🎓 **Chapter Summary**: Multimodal Agents free AI from text-only interaction. By integrating visual understanding, image generation, speech recognition, and synthesis, we built a more natural and powerful personal assistant.

> 🎉 **Book Summary**: From the basic concepts in Chapter 1 to the multimodal practice in Chapter 25, you have completed the full learning path of Agent development. You have learned tool calling, memory systems, planning and reasoning, RAG, multi-Agent collaboration, secure deployment, and other core technologies. Now go build your own Agent applications!

---

[Appendix A: Common Prompt Template Collection →](../appendix/prompt_templates.md)
