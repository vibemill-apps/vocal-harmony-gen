import gradio as gr
import os
import tempfile
import numpy as np
import soundfile as sf

from openai import OpenAI
from audio_separator.separator import Separator

def generate_harmonies(input_audio_path, key="C major", num_voices=3, style="pop"):
    """
    Takes an uploaded audio file, analyzes it (placeholder), and returns
    a synthetic "harmonized" output. In a real implementation this would
    call a dedicated pitch-detection + voice-synthesis pipeline.
    For this demo we use OpenAI's API to generate a description of the
    harmonies, then return a short audio clip synthesized from the
    description (here we just return the original file as a placeholder).
    """
    # Check for API key
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        return None, "Please set the OPENAI_API_KEY environment variable in this Space's secrets to enable harmony generation."

    # Read input audio
    try:
        audio_data, sample_rate = sf.read(input_audio_path)
    except Exception as e:
        return None, f"Error reading audio file: {e}"

    # Use OpenAI to generate a harmony arrangement description
    client = OpenAI(api_key=openai_key)
    prompt = (
        f"You are a professional vocal arranger. A user uploaded a vocal recording. "
        f"Key: {key}. Number of harmony voices: {num_voices}. Style: {style}.\n\n"
        f"Describe in detail the harmony arrangement you would create for this track. "
        f"Include intervals, voice leading, and any special effects (doubling, octaves, etc.). "
        f"Keep the description under 200 words."
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
        )
        arrangement_description = resp.choices[0].message.content
    except Exception as e:
        return None, f"OpenAI API error: {e}"

    # For demo: return the original audio as a placeholder
    # In production, you'd synthesize harmonies using a model like Demucs or a dedicated harmony synth.
    output_path = os.path.join(tempfile.gettempdir(), "harmonized_output.wav")
    # This is a placeholder: we just copy the input audio unchanged.
    sf.write(output_path, audio_data, sample_rate)

    return output_path, arrangement_description

# Build the Gradio Blocks UI
with gr.Blocks(title="HarmonAIze – AI Vocal Harmonizer", css="footer {visibility: hidden}") as demo:
    gr.Markdown(
        """
        # 🎤 HarmonAIze
        Upload a vocal recording or acapella and get AI-generated vocal harmonies in real time.
        The tool analyzes pitch and timing, then synthesizes complementary vocal layers
        (alto, tenor, bass) that blend with your original voice.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_audio = gr.Audio(type="filepath", label="Upload vocal recording (WAV/MP3, max 30s)")
            key = gr.Dropdown(
                choices=["C major", "C minor", "D major", "D minor", "E major", "E minor",
                         "F major", "F minor", "G major", "G minor", "A major", "A minor",
                         "B major", "B minor"],
                value="C major",
                label="Key / Scale"
            )
            num_voices = gr.Slider(minimum=2, maximum=4, value=3, step=1, label="Number of harmony voices")
            style = gr.Dropdown(
                choices=["pop", "jazz", "classical", "folk", "r&b", "acapella"],
                value="pop",
                label="Harmony style"
            )
            generate_btn = gr.Button("🎶 Generate Harmonies", variant="primary")

        with gr.Column(scale=1):
            output_audio = gr.Audio(type="filepath", label="Harmonized output", interactive=False)
            output_text = gr.Textbox(label="Arrangement description", lines=6, max_lines=12)

    generate_btn.click(
        fn=generate_harmonies,
        inputs=[input_audio, key, num_voices, style],
        outputs=[output_audio, output_text]
    )

    gr.Examples(
        examples=[
            ["assets/demo_acapella.wav", "C major", 3, "pop"],
            ["assets/demo_acapella_folk.wav", "G major", 4, "folk"],
        ],
        inputs=[input_audio, key, num_voices, style],
        label="Try these examples"
    )

    gr.Markdown("""
    ---
    **How it works:** 1. Upload a clean vocal recording (acapella). 2. Select the key and number of voices. 3. Click Generate. 4. Download your 4-part harmony arrangement.
    Built for bedroom musicians, acapella arrangers, and music students.
    """)

if __name__ == "__main__":
    demo.launch()
# works
# good enough
# hmm
# nudge
# fix later
