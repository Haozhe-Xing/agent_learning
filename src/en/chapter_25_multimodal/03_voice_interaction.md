# 25.3 Voice Interaction Integration

> **Section Goal**: Integrate speech recognition (STT) and text-to-speech (TTS) capabilities into the Agent, and understand real-time voice processing architecture and multilingual support strategies.

![Voice Interaction Architecture](../svg/chapter_25_multimodal_03_voice.svg)

---

## Voice Interaction Architecture Overview

The core challenge of voice Agents is **latency**. Users expect voice interaction to feel "as natural as talking to a person," meaning the delay from finishing speaking to hearing a reply cannot exceed 1–2 seconds. The entire pipeline involves three latency sources:

| Stage | Typical Latency | Optimization Direction |
|-------|----------------|----------------------|
| Speech Recognition (STT) | 0.5–2s | Streaming recognition, endpoint detection |
| Agent Reasoning | 1–5s | Streaming output, caching |
| Text-to-Speech (TTS) | 0.3–1s | Streaming synthesis, pre-generation |
| **End-to-End Total Latency** | **2–8s** | **Full-pipeline streaming** |

### Two Architecture Patterns

**Pattern 1: Sequential Processing (STT → LLM → TTS)**

After audio recording is complete, perform speech recognition, LLM reasoning, and speech synthesis in sequence. Simple to implement, higher latency (3–8 seconds), suitable for scenarios with low real-time requirements. The first half of this section uses this pattern.

**Pattern 2: Full-Pipeline Streaming**

Speech recognition transcribes while listening, LLM outputs while thinking, TTS synthesizes while playing — three stages execute in parallel pipeline. Latency can be reduced to 1–2 seconds, but implementation complexity is high. A speech-to-speech model can also stream audio directly, as shown below.

---

## Speech Recognition (Speech-to-Text)

Use OpenAI's Whisper model to convert speech to text:

```python
from openai import OpenAI
from pathlib import Path

class SpeechToText:
    """Speech-to-text tool"""
    
    def __init__(self):
        self.client = OpenAI()
    
    def transcribe(
        self,
        audio_path: str,
        language: str = "en"
    ) -> str:
        """Convert an audio file to text"""
        
        with open(audio_path, "rb") as audio_file:
            transcript = self.client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language=language,
                response_format="text"
            )
        
        return transcript
    
    def transcribe_with_timestamps(
        self,
        audio_path: str,
        language: str = "en"
    ) -> dict:
        """Transcribe and return timestamps"""
        
        with open(audio_path, "rb") as audio_file:
            transcript = self.client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language=language,
                response_format="verbose_json",
                timestamp_granularities=["segment"]
            )
        
        return {
            "text": transcript.text,
            "segments": [
                {
                    "text": seg.text,
                    "start": seg.start,
                    "end": seg.end
                }
                for seg in (transcript.segments or [])
            ]
        }


# Usage example
stt = SpeechToText()
text = stt.transcribe("user_voice.mp3")
print(f"User said: {text}")
```

---

## Text-to-Speech

Convert the Agent's text replies to audio:

```python
class TextToSpeech:
    """Text-to-speech tool"""
    
    VOICES = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
    
    def __init__(self, voice: str = "nova"):
        self.client = OpenAI()
        self.voice = voice
    
    def speak(
        self,
        text: str,
        output_path: str = "response.mp3",
        speed: float = 1.0
    ) -> str:
        """Convert text to an audio file"""
        
        response = self.client.audio.speech.create(
            model="tts-1",       # or "tts-1-hd" for high quality
            voice=self.voice,
            input=text,
            speed=speed          # 0.25 - 4.0
        )
        
        response.stream_to_file(output_path)
        return output_path
    
    def stream_speak(self, text: str):
        """Streaming speech synthesis (generate and play simultaneously)"""
        
        response = self.client.audio.speech.create(
            model="tts-1",
            voice=self.voice,
            input=text
        )
        
        # Return byte stream, can be received and played simultaneously
        return response.content


# Usage example
tts = TextToSpeech(voice="nova")
tts.speak("Hello! I'm your AI assistant. How can I help you today?")
```

---

## Voice Conversation Loop

```python
import asyncio

class VoiceConversation:
    """Voice conversation system"""
    
    def __init__(self, agent_func):
        self.stt = SpeechToText()
        self.tts = TextToSpeech(voice="nova")
        self.agent = agent_func  # Agent processing function
    
    async def process_voice(self, audio_path: str) -> str:
        """Process one round of voice conversation"""
        
        # 1. Audio → Text
        print("🎤 Recognizing speech...")
        user_text = self.stt.transcribe(audio_path)
        print(f"📝 Recognition result: {user_text}")
        
        # 2. Agent processing
        print("🤔 Agent thinking...")
        response_text = await self.agent(user_text)
        print(f"💬 Agent reply: {response_text}")
        
        # 3. Text → Audio
        print("🔊 Generating audio...")
        audio_output = self.tts.speak(response_text)
        print(f"✅ Audio saved: {audio_output}")
        
        return audio_output
```

---

## OpenAI Realtime API: Low-Latency Voice Interaction

In late 2024, OpenAI launched the Realtime API <sup>[1]</sup>, supporting direct audio input/output (Audio-in, Audio-out), bypassing the traditional STT → LLM → TTS three-stage process with latency that depends on the network, turn detection and model response time.

### Core Features

- **Speech-to-Speech**: The model directly receives audio input and generates audio output, without intermediate text conversion steps
- **WebSocket persistent connection**: Establishes a persistent connection via WebSocket, supporting bidirectional real-time communication
- **Function Calling**: Even in voice mode, the Agent can call external tools
- **Voice Activity Detection (VAD)**: Built-in endpoint detection, automatically determines when the user has finished speaking

### Read an Audio Event Offline

The [preview API was retired](https://developers.openai.com/api/docs/deprecations). The [WebSocket API](https://developers.openai.com/api/docs/guides/realtime-websocket) configures audio under `session.audio`. This example covers connection setup and [incoming events](https://developers.openai.com/api/docs/guides/realtime-conversations/). The final two lines run offline. The base64 string `AAA=` represents two zero bytes, one silent 16-bit PCM sample.

```python
import base64
import json

class RealtimeVoiceAgent:
    url = "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1"

    def __init__(self, instructions):
        self.instructions = instructions

    def settings(self):
        return {"type": "session.update", "session": {
            "type": "realtime", "instructions": self.instructions,
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "turn_detection": {"type": "server_vad", "threshold": 0.5,
                                       "silence_duration_ms": 500}
                },
                "output": {"format": {"type": "audio/pcm", "rate": 24000}}
            }
        }}

    @staticmethod
    def parse(event):
        kind = event["type"]
        if kind == "response.output_audio.delta":
            return "audio", base64.b64decode(event["delta"], validate=True)
        if kind == "response.output_audio_transcript.done":
            return "transcript", event["transcript"]
        if kind == "response.function_call_arguments.done":
            return "review", (event["call_id"], event["name"], event["arguments"])
        if kind == "error":
            raise RuntimeError(event["error"]["message"])
        return None

    async def events(self, ws):
        await ws.send(json.dumps(self.settings()))
        async for message in ws:
            item = self.parse(json.loads(message))
            if item is not None:
                yield item

    async def connect(self, api_key):
        from websockets.asyncio.client import connect
        headers = {"Authorization": f"Bearer {api_key}"}
        async with connect(self.url, additional_headers=headers) as ws:
            async for item in self.events(ws):
                yield item

agent = RealtimeVoiceAgent("Give a short reply.")
assert agent.parse({"type": "response.output_audio.delta",
                    "delta": "AAA="}) == ("audio", bytes(2))
```

The optional server-side `connect` adapter needs a client library with `websockets.asyncio`. A complete call also needs a concurrent input stream and a player that consumes the returned audio chunks in order. The completed transcript contains text. Tool events go to review without executing anything. For occasional voice notes the earlier staged approach is easier to debug.

---

## Multilingual and Dialect Support

### Whisper's Language Capabilities

OpenAI Whisper supports speech recognition in 99 languages, but accuracy varies significantly across languages:

| Language Category | Representative Languages | WER (Word Error Rate) | Recommendation |
|------------------|--------------------------|----------------------|----------------|
| High-resource languages | English, Mandarin Chinese | < 5% | Use directly, excellent results |
| Medium-resource languages | Japanese, Korean, German | 5–15% | Usable, recommend specifying `language` parameter |
| Low-resource languages | Cantonese, Tibetan, dialects | 15–30% | Requires post-processing correction |

### Multilingual Agent Design Strategy

```python
class MultilingualVoiceAgent:
    """Multilingual voice Agent"""
    
    # Language to TTS voice mapping
    VOICE_MAP = {
        "en": "alloy",     # English uses alloy
        "zh": "nova",      # Chinese uses nova (more natural)
        "ja": "shimmer",   # Japanese uses shimmer
    }
    
    def __init__(self):
        self.stt = SpeechToText()
        self.client = OpenAI()
    
    async def detect_and_respond(self, audio_path: str) -> str:
        """Auto-detect language and reply in the same language"""
        
        # Whisper auto-detects language
        with open(audio_path, "rb") as f:
            result = self.client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="verbose_json"
            )
        
        detected_lang = result.language  # e.g., "english", "chinese"
        lang_code = {"chinese": "zh", "english": "en", "japanese": "ja"
                    }.get(detected_lang, "en")
        
        # Reply in the detected language
        voice = self.VOICE_MAP.get(lang_code, "nova")
        
        # Agent processing (specify reply language in System Prompt)
        response = await self._process_with_language(result.text, lang_code)
        
        # Synthesize speech with the corresponding language voice
        tts = TextToSpeech(voice=voice)
        return tts.speak(response)
```

---

## Voice Sentiment Analysis

Voice conveys not only text information but also emotional cues (tone, speed, pitch). In customer service, mental health, and other scenarios, recognizing user emotions has important value:

```python
class VoiceSentimentAnalyzer:
    """Voice-based sentiment analysis"""
    
    def __init__(self):
        self.client = OpenAI()
    
    async def analyze(self, audio_path: str) -> dict:
        """Analyze the text content and sentiment of speech"""
        
        # Step 1: Transcribe speech
        with open(audio_path, "rb") as f:
            transcript = self.client.audio.transcriptions.create(
                model="whisper-1", file=f, 
                response_format="verbose_json",
                timestamp_granularities=["segment"]
            )
        
        # Step 2: Let LLM analyze sentiment
        # Note: This only analyzes the sentiment of the text semantics.
        # True acoustic sentiment analysis requires specialized models (e.g., emotion2vec)
        analysis_prompt = f"""Analyze the sentiment of the following speech transcription, return JSON:
{{
  "text": "original text",
  "sentiment": "positive/neutral/negative",
  "emotion": "primary emotion (e.g., happy, anxious, angry, calm)",
  "urgency": "high/medium/low",
  "confidence": 0.0-1.0
}}

Transcription: {transcript.text}"""
        
        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": analysis_prompt}],
            response_format={"type": "json_object"}
        )
        
        return json.loads(response.choices[0].message.content)
```

---

## Voice Agent Design Patterns

In practice, voice Agents have several common design patterns:

### Pattern 1: Voice Frontend + Text Backend

The simplest pattern. Voice is just the "skin" for input/output; the Agent core still processes text. Suitable for the vast majority of scenarios.

```
🎤 User voice → [STT] → Text → [Agent] → Text → [TTS] → 🔊 Voice reply
```

### Pattern 2: Voice-Aware Agent

The Agent can perceive voice characteristics (speed, pauses, emotion) and adjust reply strategy accordingly. For example, when detecting urgency in the user's tone, reply more concisely and directly.

### Pattern 3: Continuous Listening Agent

The Agent continuously monitors ambient audio and activates when it detects a wake word or specific event. Suitable for smart home and in-car scenarios. Requires a lightweight local VAD (Voice Activity Detection) model.

### Pattern Comparison

| Pattern | Complexity | Latency | Applicable Scenarios |
|---------|-----------|---------|---------------------|
| Voice frontend + text backend | ⭐ | 3–8s | General assistants, customer service |
| Voice-aware Agent | ⭐⭐⭐ | 3–8s | Emotional customer service, counseling |
| Continuous listening Agent | ⭐⭐⭐⭐ | 1–3s | Smart home, in-car |
| Realtime API Agent | ⭐⭐ | 0.5–2s | Real-time conversation, phone Agent |

---

## References

[1] OpenAI. "Realtime API." OpenAI Platform Documentation, 2024. https://platform.openai.com/docs/guides/realtime

---

## Summary

| Feature | Model | Description |
|---------|-------|-------------|
| Speech recognition | Whisper | Supports 50+ languages, high accuracy |
| Text-to-speech | TTS-1 | 6 voice options |
| Voice conversation | Combined use | Complete STT → Agent → TTS pipeline |

---

[Next: 21.4 Practice: Multimodal Personal Assistant →](./04_practice_multimodal_assistant.md)