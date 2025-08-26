import os
import time
import asyncio
import google.generativeai as genai
from kokoro import KPipeline
import sounddevice as sd
import threading
from concurrent.futures import ThreadPoolExecutor

model = genai.GenerativeModel("gemini-2.5-flash")
chat = model.start_chat(history=[])
# Configure Gemini
genai.configure(api_key="AIzaSyBv2q-6HtNivnDHcO7g10xduGQoIZoxTlc")

# Initialize Kokoro
pipeline = KPipeline(lang_code='a')
# Create thread pools for TTS and audio playback
tts_executor = ThreadPoolExecutor(max_workers=1)  # Single TTS thread to prevent overlapping
audio_executor = ThreadPoolExecutor(max_workers=1)  # Single audio thread for sequential playback
audio_queue = asyncio.Queue()  # Queue for managing audio playback order

def play_audio(sentence, chunk_number):
    """Play audio in background thread (non-blocking)."""
    start_time = time.time()
    
    def tts_worker():
        """Handle TTS generation in a separate thread."""
        tts_start = time.time()
        try:
            generator = pipeline(sentence.strip(), voice="af_heart")
            for _, _, audio in generator:
                tts_end = time.time()
                print(f"Chunk {chunk_number}: TTS Generation took {tts_end - tts_start:.3f}s")
                return audio
        except Exception as e:
            print(f"Error in TTS generation: {e}")
            return None

    def audio_worker(audio_data):
        """Handle audio playback in a separate thread."""
        if audio_data is not None:
            play_start = time.time()
            try:
                sd.play(audio_data, samplerate=24000)
                sd.wait()  # Wait for this chunk to finish before playing next
                play_end = time.time()
                print(f"Chunk {chunk_number}: Audio playback took {play_end - play_start:.3f}s")
                print(f"Chunk {chunk_number}: Total processing time {play_end - start_time:.3f}s")
            except Exception as e:
                print(f"Error in audio playback: {e}")

    # Submit TTS generation to its own thread
    future = tts_executor.submit(tts_worker)
    audio_data = future.result()
    
    # Submit audio playback to its own thread
    if audio_data is not None:
        return audio_executor.submit(audio_worker, audio_data)

async def stream_and_speak(user):
    """Stream Gemini output token-by-token and speak in chunks asynchronously."""
    print("\nStarting new conversation...")
    response_stream = chat.send_message(user, stream=True)
    buffer = ""
    futures = []
    chunk_counter = 0

    for chunk in response_stream:
        if not chunk.text:
            continue
        buffer += chunk.text

        # Process very small chunks for faster TTS generation
        words = buffer.split()
        if len(words) >= 8:  # Process every 8 words max for natural phrases
            chunk_counter += 1
            # Take first 8 words for processing
            text_to_speak = " ".join(words[:8])
            # Find the last punctuation mark for natural break
            last_punct = max(
                text_to_speak.rfind('.'),
                text_to_speak.rfind(','),
                text_to_speak.rfind('!'),
                text_to_speak.rfind('?'),
                text_to_speak.rfind(';')
            )
            if last_punct != -1:
                # Break at punctuation if found
                text_to_speak = text_to_speak[:last_punct + 1]
                words_spoken = len(text_to_speak.split())
                buffer = " ".join(words[words_spoken:])
            else:
                # If no punctuation, just take the first 8 words
                buffer = " ".join(words[8:])
            
            print(f"\nChunk {chunk_counter}: Processing text: '{text_to_speak}'")
            future = play_audio(text_to_speak, chunk_counter)
            if future:  # Only add if TTS generation was successful
                futures.append(future)
            
            # Clean up completed futures to free resources
            done_futures = [f for f in futures if f.done()]
            for f in done_futures:
                futures.remove(f)


        # Give other tasks a chance to run
        await asyncio.sleep(0.01)

    # Final leftover
    if buffer.strip():
        chunk_counter += 1
        futures.append(play_audio(buffer, chunk_counter))
    
    # Wait for all audio to finish
    for future in futures:
        future.result()

async def main():
    print("💬 Real-time AI Voice Chat")

    while True:
        user = input("\nYou: ").strip()
        if user.lower() in {"exit", "quit"}:
            break

        print("🤖 Bot (speaking live)...")
        await stream_and_speak(user=user)

if __name__ == "__main__":
    # Run the async main loop
    asyncio.run(main())
